"""Unit tests for Nemotron 3 Nano Mamba-2 S0/O hooks, decay-persistence physics, and LoRA placement."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_nemotron_3_nano_30b_geometry_matches_spec() -> None:
    pytest.importorskip("torch")
    from blood_bench.nemotron_hooks import NemotronMamba2Config

    cfg = NemotronMamba2Config()
    assert cfg.num_hidden_layers == 52
    assert len(cfg.mamba_layer_indices) == 23
    assert cfg.state_params_per_layer == 64 * 64 * 128
    assert cfg.total_state_params == 23 * 64 * 64 * 128  # 12,058,624 FP32 params (46.0 MiB)


def test_nemotron_batch_one_cache_owns_only_the_convolution_tail() -> None:
    torch = pytest.importorskip("torch")
    from blood_bench.nemotron_hooks import TinyNemotronMamba2Model

    model = TinyNemotronMamba2Model.create(seed=5)
    cache = model.make_cache()
    with torch.inference_mode():
        model(torch.arange(32).unsqueeze(0), cache=cache)
    for index in model.cfg.mamba_layer_indices:
        tail = cache.conv_states[index]
        assert tail.shape == (1, 3, model.layers[index].mixer.conv_dim)
        assert tail.untyped_storage().nbytes() == tail.numel() * tail.element_size()


def test_nemotron_mamba2_cached_decode_matches_full_with_s0_and_o() -> None:
    torch = pytest.importorskip("torch")
    from blood_bench.nemotron_hooks import (
        NemotronStateAdapter,
        TinyNemotronMamba2Model,
        discover_mamba2_sites,
    )

    model = TinyNemotronMamba2Model.create(seed=5)
    sites = discover_mamba2_sites(model)
    assert len(sites) == 3  # "MEM*EM" has 3 Mamba-2 layers

    adapter = NemotronStateAdapter(sites, use_s0=True, use_o=True)
    with torch.no_grad():
        torch.manual_seed(9)
        for p in adapter.parameters():
            p.normal_(0.0, 0.15)

    ids = torch.tensor([[4, 12, 27, 9, 31, 63]], dtype=torch.long)
    with torch.inference_mode():
        full_logits = model(ids, s0=adapter.s0_dict, s_offset=adapter.o_dict)
        cache = model.make_cache(s0=adapter.s0_dict)
        prefill = model(ids[:, :4], cache=cache, s_offset=adapter.o_dict)
        step1 = model(ids[:, 4:5], cache=cache, s_offset=adapter.o_dict)
        step2 = model(ids[:, 5:6], cache=cache, s_offset=adapter.o_dict)
        cached_logits = torch.cat((prefill, step1, step2), dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=1e-4, rtol=1e-4)


def test_nemotron_mamba2_s0_decays_while_o_persists() -> None:
    """Verify Mamba-2's uniform scalar decay washes out S0 over long sequences while O persists."""
    torch = pytest.importorskip("torch")
    from blood_bench.nemotron_hooks import (
        NemotronStateAdapter,
        TinyNemotronMamba2Model,
        discover_mamba2_sites,
    )

    model = TinyNemotronMamba2Model.create(seed=13)
    sites = discover_mamba2_sites(model)
    # Use a single long sequence so uniform scalar decay exp(dt * A) << 1 washes out S0 by the tail.
    ids = torch.randint(0, model.cfg.vocab_size, (1, 64), dtype=torch.long)

    s0_adapter = NemotronStateAdapter(sites, use_s0=True, use_o=False)
    o_adapter = NemotronStateAdapter(sites, use_s0=False, use_o=True)
    with torch.no_grad():
        torch.manual_seed(21)
        for s in sites:
            val = torch.randn(s.shape) * 0.5
            s0_adapter.s0[s.key].copy_(val)
            o_adapter.s_offset[s.key].copy_(val)

    with torch.inference_mode():
        base_logits = model(ids)
        s0_logits = model(ids, s0=s0_adapter.s0_dict)
        o_logits = model(ids, s_offset=o_adapter.o_dict)

    s0_early = (s0_logits[0, 0] - base_logits[0, 0]).norm().item()
    s0_late = (s0_logits[0, -1] - base_logits[0, -1]).norm().item()
    o_late = (o_logits[0, -1] - base_logits[0, -1]).norm().item()

    assert s0_late < s0_early * 0.25, f"Expected S0 to decay sharply: early={s0_early:.4f}, late={s0_late:.4f}"
    assert o_late > s0_late * 2.0, f"Expected non-decaying O to persist at tail: o_late={o_late:.4f}, s0_late={s0_late:.4f}"


def test_nemotron_state_adapter_training_and_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F

    from blood_bench.nemotron_hooks import (
        NemotronStateAdapter,
        TinyNemotronMamba2Model,
        discover_mamba2_sites,
    )

    model = TinyNemotronMamba2Model.create(seed=2)
    model.requires_grad_(False)
    base_embed = model.embed_tokens.weight.detach().clone()
    sites = discover_mamba2_sites(model)

    adapter = NemotronStateAdapter(sites, use_s0=True, use_o=True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=5e-2)
    ids = torch.tensor([[3, 7, 15, 22, 41, 19, 8]], dtype=torch.long)

    losses = []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        logits = model(ids[:, :-1], s0=adapter.s0_dict, s_offset=adapter.o_dict)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]
    assert torch.equal(base_embed, model.embed_tokens.weight)

    out_path = tmp_path / "nemotron_s0_o.safetensors"
    adapter.save(out_path)

    reloaded = NemotronStateAdapter(sites, use_s0=True, use_o=True)
    meta = reloaded.load(out_path)
    assert meta["adapter_kind"] == "bundle"
    for s in sites:
        assert torch.allclose(adapter.s0[s.key], reloaded.s0[s.key])
        assert torch.allclose(adapter.s_offset[s.key], reloaded.s_offset[s.key])


def test_nemotron_lora_targets_disjoint_vs_all() -> None:
    pytest.importorskip("torch")
    from blood_bench.nemotron_hooks import (
        TinyNemotronMamba2Model,
        discover_mamba2_sites,
        iter_nemotron_lora_targets,
    )

    model = TinyNemotronMamba2Model.create(seed=0)
    mamba_indices = {s.layer_idx for s in discover_mamba2_sites(model)}

    disjoint = iter_nemotron_lora_targets(model, placement="disjoint")
    overlapping = iter_nemotron_lora_targets(model, placement="all")

    assert len(disjoint) > 0
    for name in disjoint:
        idx = int(name.split(".")[1])
        assert idx not in mamba_indices

    assert len(overlapping) > len(disjoint)
    assert any(int(n.split(".")[1]) in mamba_indices for n in overlapping)
