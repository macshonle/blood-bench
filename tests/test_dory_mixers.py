"""Dory mixer parity against explicit repeat and FP32 recurrence references."""

import pytest

torch = pytest.importorskip("torch")

from torch.nn import functional as F

from blood_bench import dory_torch as dory


@pytest.fixture
def cfg():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(421)
        yield dory.DoryConfig(
            hidden_size=16, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        )


def _repeated_attention(layer, x):
    b, t, _ = x.shape
    q = layer.q_proj(x).view(b, t, layer.nh, layer.d).transpose(1, 2)
    k = layer.k_proj(x).view(b, t, layer.nkv, layer.d).transpose(1, 2)
    v = layer.v_proj(x).view(b, t, layer.nkv, layer.d).transpose(1, 2)
    y = F.scaled_dot_product_attention(
        q, k.repeat_interleave(layer.groups, 1), v.repeat_interleave(layer.groups, 1), is_causal=True,
    )
    return layer.o_proj(y.transpose(1, 2).reshape(b, t, -1))


@pytest.mark.parametrize("chunks", [(8,), (4, 3, 1)])
def test_attention_repeats_kv_only_for_masked_prefill(cfg, monkeypatch, chunks):
    layer = dory._Attention(cfg)
    x = torch.randn(2, 8, cfg.hidden_size, requires_grad=True)
    expected = _repeated_attention(layer, x)
    sdpa = F.scaled_dot_product_attention
    calls = []

    def observe(q, k, v, **kwargs):
        calls.append((k.shape[1], v.shape[1], kwargs.get("enable_gqa", False), kwargs.get("attn_mask") is not None))
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", observe)
    cache = dory._KVCache() if len(chunks) > 1 else None
    actual = torch.cat([layer(part, cache=cache) for part in x.split(chunks, dim=1)], dim=1)
    unmasked = (layer.nkv, layer.nkv, True, False)
    masked = (layer.nh, layer.nh, False, True)
    if cache is None:
        assert calls == [unmasked]
    else:
        assert calls == [unmasked, masked, unmasked]
        assert cache.k.shape[1] == cache.v.shape[1] == layer.nkv
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    inputs = (x, *layer.parameters())
    grad = torch.randn_like(actual)
    got = torch.autograd.grad(actual, inputs, grad)
    ref = torch.autograd.grad(expected, inputs, grad)
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


@pytest.mark.parametrize("error", [TypeError("unexpected keyword 'enable_gqa'"), RuntimeError("GQA unsupported")])
def test_gqa_fallback_only_for_unsupported_backend(cfg, monkeypatch, error):
    layer = dory._Attention(cfg)
    x = torch.randn(1, 4, cfg.hidden_size)
    expected = _repeated_attention(layer, x)
    sdpa = F.scaled_dot_product_attention

    def unsupported(q, k, v, **kwargs):
        if kwargs.get("enable_gqa"):
            raise error
        assert q.shape[1] == k.shape[1] == v.shape[1]
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", unsupported)
    torch.testing.assert_close(layer(x), expected, atol=1e-6, rtol=0)
    error = torch.OutOfMemoryError("out of memory")
    with pytest.raises(torch.OutOfMemoryError):
        layer(x)


def test_gdp_batch_one_cache_owns_only_the_convolution_tail(cfg):
    layer = dory._GDP(cfg)
    cache = dory._GDPCache()
    with torch.inference_mode():
        layer(torch.randn(1, 32, cfg.hidden_size), cache=cache)
    tail = cache.conv_tail
    assert tail.shape == (1, 3, layer.conv1d.in_channels)
    assert tail.untyped_storage().nbytes() == tail.numel() * tail.element_size()


def _delta(state, key, value, beta):
    key = key.unsqueeze(-2)
    residual = value - (state * key).sum(-1)
    return state + (residual * beta.unsqueeze(-1)).unsqueeze(-1) * key


def _cpu_fla(q, k, v, g, beta, *, scale, initial_state, output_final_state, use_qk_l2norm_in_kernel):
    """Differentiable virtual-step kernel with the FLA input and output layouts."""
    assert scale == 1.0 and not use_qk_l2norm_in_kernel
    assert q.dtype == k.dtype == v.dtype
    assert initial_state.dtype == g.dtype == beta.dtype == torch.float32
    state = initial_state.transpose(-1, -2)
    outputs = []
    for i in range(q.shape[1]):
        state = state * g[:, i, :, None, None].exp()
        state = _delta(state, k[:, i].float(), v[:, i].float(), beta[:, i])
        outputs.append((state * q[:, i].float().unsqueeze(-2)).sum(-1))
    return torch.stack(outputs, dim=1).to(q.dtype), state.transpose(-1, -2) if output_final_state else None


def _reference_gdp(layer, x, s0, offset, fused):
    """Pre-optimization FP32 expansion, FLA conversion and readout."""
    b, t, _ = x.shape
    m, h, k, d, v = layer.m, layer.hv, layer.hk, layer.dk, layer.dv
    mixed = torch.cat((layer.v_proj(x), layer.k_proj(x), layer.q_proj(x)), dim=-1)
    conv_in = F.pad(mixed, (0, 0, layer.kernel_size - 1, 0))
    conv = F.silu(layer.conv1d(conv_in.transpose(1, 2)).transpose(1, 2))
    value, key, query = conv.split((m * h * v, m * k * d, k * d), dim=-1)
    value = value.reshape(b, t, m, h, v).float()
    key = dory._rms(key.reshape(b, t, m, k, d).float(), 1e-6 / d).to(x.dtype) * d**-0.5
    query = dory._rms(query.reshape(b, t, k, d).float(), 1e-6 / d).to(x.dtype) / d
    key = key.repeat_interleave(h // k, dim=-2).float()
    query = query.repeat_interleave(h // k, dim=-2).float()
    log_decay = -layer.A_log.float().exp() * F.softplus(layer.a_proj(x).float() + layer.dt_bias.float())
    beta = layer.b_proj(x).sigmoid().reshape(b, t, m, h).float()
    state = s0.unsqueeze(0)
    if fused:
        q = x.new_zeros(b, t, m, h, d)
        q[:, :, -1] = query.to(x.dtype)
        g = log_decay.new_zeros(b, t, m, h)
        g[:, :, 0] = log_decay
        outputs, state = _cpu_fla(
            q.flatten(1, 2), key.to(x.dtype).flatten(1, 2).contiguous(),
            value.to(x.dtype).flatten(1, 2).contiguous(), g.flatten(1, 2), beta.flatten(1, 2),
            scale=1.0, initial_state=state.transpose(-1, -2).contiguous(),
            output_final_state=True, use_qk_l2norm_in_kernel=False,
        )
        state = state.transpose(-1, -2).contiguous()
        out = outputs[:, m - 1 :: m].float()
    else:
        decay = log_decay.exp()
        outputs = []
        for i in range(t):
            state = state * decay[:, i, :, None, None]
            for j in range(m):
                state = _delta(state, key[:, i, j], value[:, i, j], beta[:, i, j])
            outputs.append((state * query[:, i].unsqueeze(-2)).sum(-1))
        out = torch.stack(outputs, dim=1)
    if offset is not None:
        out = out + torch.einsum("bthk,hdk->bthd", query, offset)
    gated = out.flatten(2).to(x.dtype).float() * F.silu(layer.z_proj(x).float())
    normed = dory._rms(gated.reshape(b, t, k, -1), layer.eps).flatten(2)
    return layer.out_proj((normed * layer.norm.weight.float()).to(x.dtype)), state


@pytest.mark.parametrize("length,fused,dtype,use_offset", [
    (1, False, torch.float32, True), (4, False, torch.float32, True),
    (4, True, torch.float32, True), (4, True, torch.bfloat16, True), (4, True, torch.bfloat16, False),
])
def test_gdp_state_output_and_gradients(cfg, monkeypatch, length, fused, dtype, use_offset):
    layer = dory._GDP(cfg).to(dtype)
    x = torch.randn(1, length, cfg.hidden_size, dtype=dtype, requires_grad=True)
    s0 = torch.randn(layer.hv, layer.dv, layer.dk, requires_grad=True)
    offset = torch.randn_like(s0, requires_grad=True) if use_offset else None
    expected, expected_state = _reference_gdp(layer, x, s0, offset, fused)
    calls = []

    def kernel(q, k, v, *args, **kw):
        calls.append(q.shape[1])
        assert q.dtype == dtype
        return _cpu_fla(q, k, v, *args, **kw)

    if fused:
        monkeypatch.delenv("BLOOD_BENCH_DISABLE_FLA", raising=False)
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: tensor is x))
        monkeypatch.setattr(dory, "_get_fla_chunk_gdr", lambda: kernel)
    cache = dory._GDPCache()
    actual = layer(x, cache=cache, s0=s0, s_offset=offset)
    assert calls == ([length * layer.m] if fused else [])
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(cache.state, expected_state, atol=1e-6, rtol=0)
    inputs = (x, s0, *layer.parameters()) if offset is None else (x, s0, offset, *layer.parameters())
    grad = torch.randn_like(actual)
    got = torch.autograd.grad(actual, inputs, grad)
    ref = torch.autograd.grad(expected, inputs, grad)
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
