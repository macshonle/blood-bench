"""Offline CPU probes for the HF-shaped branch, including real tiny HF mixers."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from blood_bench.nemotron_hooks import (
    NemotronStateAdapter,
    TinyNemotronMamba2Model,
    discover_mamba2_sites,
)
from blood_bench.nemotron_state import forward_logits


class HFShape(torch.nn.Module):
    """A wrapper with no first-class adapter parameters on its forward signature."""

    def __init__(self):
        super().__init__()
        self.backbone = TinyNemotronMamba2Model.create(seed=7)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.backbone(input_ids, **kwargs))


def _native_hf():
    pytest.importorskip("transformers.models.nemotron_h")
    from transformers import NemotronHConfig, NemotronHForCausalLM

    # No downloads or pretrained weights. Include attention so the cache runs
    # the hybrid path and exercise grouped state readout with unequal dimensions.
    config = NemotronHConfig(
        vocab_size=128, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, mamba_num_heads=4, mamba_head_dim=8, ssm_state_size=12,
        n_groups=2, conv_kernel=4, chunk_size=4, attn_implementation="eager",
        layers_block_type=["linear_attention", "full_attention", "linear_attention"],
        hybrid_override_pattern="M*M",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return NemotronHForCausalLM(config).float()


@pytest.fixture(autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("factory", [HFShape, _native_hf])
@pytest.mark.parametrize("use_s0,use_o", [(True, False), (False, True), (True, True)])
def test_live_state_gradient_step_logits_and_reload(tmp_path, factory, use_s0, use_o):
    model = factory().eval().requires_grad_(False)
    sites = discover_mamba2_sites(model)
    adapter = NemotronStateAdapter(sites, use_s0=use_s0, use_o=use_o)
    ids = torch.tensor([[3, 6, 9, 10, 11], [1, 2, 3, 4, 5]])

    def adapted(state):
        return forward_logits(model, ids, s0=state.s0_dict, s_offset=state.o_dict)

    baseline = forward_logits(model, ids)
    optimizer = torch.optim.SGD(adapter.parameters(), lr=0.1)
    initial = adapted(adapter)
    torch.testing.assert_close(initial, baseline)
    initial[:, :, 3].sum().backward()
    for key, param in adapter.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, key
    optimizer.step()
    assert all(p.abs().sum() > 0 for p in adapter.parameters())
    changed = adapted(adapter)
    assert not torch.allclose(changed, baseline)
    # No adapter leakage across forwards or base weight changes.
    torch.testing.assert_close(forward_logits(model, ids), baseline)
    assert all(p.grad is None for p in model.parameters())
    if factory == HFShape:
        direct = model.backbone(ids, s0=adapter.s0_dict, s_offset=adapter.o_dict)
        torch.testing.assert_close(changed, direct)
    path = tmp_path / "trained.safetensors"
    adapter.save(path)
    restored = NemotronStateAdapter(sites, use_s0=use_s0, use_o=use_o)
    restored.load(path)
    torch.testing.assert_close(adapted(restored), changed)


def test_hf_cache_prefill_and_two_generation_steps():
    model = _native_hf().eval().requires_grad_(False)
    from transformers import DynamicCache

    cache = DynamicCache(config=model.config)
    if not hasattr(cache, "get_recurrent_state"):
        pytest.skip("Installed Transformers predates the recurrent DynamicCache API")
    adapter = NemotronStateAdapter(discover_mamba2_sites(model), use_s0=True, use_o=True)
    ids = torch.tensor([[1, 7, 10, 4, 2]])
    with torch.inference_mode():
        for i, tensor in enumerate(adapter.parameters()):
            tensor.fill_(0.025 * (i + 1))
        kwargs = {"s0": adapter.s0_dict, "s_offset": adapter.o_dict}
        full = forward_logits(model, ids, **kwargs)
        pieces = [
            forward_logits(model, chunk, cache=cache, **kwargs)
            for chunk in (ids[:, :3], ids[:, 3:4], ids[:, 4:])
        ]
        torch.testing.assert_close(torch.cat(pieces, dim=1), full, atol=1e-5, rtol=1e-4)


def test_unsupported_or_skipped_mixer_fails_closed():
    model = HFShape().eval()
    adapter = NemotronStateAdapter(discover_mamba2_sites(model), use_s0=True, use_o=False)
    ids = torch.tensor([[2, 3]])
    with pytest.raises(ValueError, match="site keys"):
        forward_logits(model, ids, s0={})
    with pytest.raises(ValueError, match="layers"):
        forward_logits(torch.nn.Identity(), ids, s0=adapter.s0_dict)
    model.forward = lambda input_ids: model.backbone(input_ids).detach()
    with pytest.raises(ValueError, match="detached"):
        forward_logits(model, ids, s0=adapter.s0_dict)
    model.forward = lambda input_ids: torch.zeros(1, 2, 128)
    with pytest.raises(NotImplementedError, match="bypassed"):
        forward_logits(model, ids, s0=adapter.s0_dict)
    assert not any(m._forward_pre_hooks for m in model.modules())


@pytest.mark.parametrize("arm", ["s0", "o", "s0+d"])
def test_trainer_updates_hf_wrapped_states_even_with_lora(tmp_path, arm):
    import json

    from blood_bench.nemotron_train import NemotronTrainConfig, train_nemotron_adapter

    class ByteTokenizer:
        def encode(self, text):
            return [byte % 128 for byte in text.encode()]

    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({
        "id": "one", "split": "train",
        "student_messages": [{"role": "user", "content": "x"}],
        "target_completion": "z",
    }))
    model = HFShape().eval()
    path = tmp_path / "trained.safetensors"
    cfg = NemotronTrainConfig(
        arm=arm, out_path=path, distill_path=data, loss="ce", epochs=1, grad_accum=1,
    )
    train_nemotron_adapter(model, ByteTokenizer(), cfg)
    adapter = NemotronStateAdapter(discover_mamba2_sites(model), use_s0=arm != "o", use_o=arm == "o")
    adapter.load(path)
    assert all(torch.isfinite(p).all() and p.abs().sum() > 0 for p in adapter.parameters())
    ids = torch.tensor([[3, 4, 5]])
    # Isolate the state contribution after reloading even for a combined arm.
    base = forward_logits(model, ids)
    changed = forward_logits(model, ids, s0=adapter.s0_dict, s_offset=adapter.o_dict)
    assert not torch.allclose(changed, base)


def test_s0_matches_native_hf_scan_started_with_same_state():
    model = _native_hf().eval().requires_grad_(False)
    from transformers import DynamicCache

    seeded = DynamicCache(config=model.config)
    if not hasattr(seeded, "get_recurrent_state"):
        pytest.skip("Installed Transformers predates the recurrent DynamicCache API")
    states = {}
    ids = torch.tensor([[1, 2, 7, 9, 5]])
    with torch.inference_mode():
        for site in discover_mamba2_sites(model):
            mixer = model.model.layers[site.layer_idx].mixer
            state = torch.linspace(-0.2, 0.2, site.numel).reshape(site.shape)
            states[site.key] = state
            # Provide an empty convolution history and initialize the live
            # model's own scan. It runs without any of our hooks.
            seeded.update_conv_state(
                torch.zeros(1, mixer.conv_dim, 0), site.layer_idx,
                conv_kernel_size=mixer.conv_kernel_size,
            )
            seeded.update_recurrent_state(state.unsqueeze(0), site.layer_idx)
        direct = model(ids, use_cache=True, cache=seeded).logits
        adapted = forward_logits(model, ids, s0=states)
        torch.testing.assert_close(adapted, direct, rtol=1e-4, atol=1e-5)


def test_native_hf_snapshot_uses_recurrent_cache(tmp_path):
    from blood_bench.nemotron_train import capture_nemotron_s0_snapshot

    class TinyTokens:
        def encode(self, text):
            return [1, 2, 3, 4]

    model = _native_hf().eval()
    meta = capture_nemotron_s0_snapshot(model, TinyTokens(), skill_text="A guide", out_path=tmp_path / "snapshot.safetensors")
    assert meta["s0_params"] == sum(site.numel for site in discover_mamba2_sites(model))
