"""Unit tests for Wave 1 Dory 2.0 trainer (`blood_bench.dory_train`) and combined adapter serving."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


class _ByteTokenizer:
    """Deterministic tiny byte-level tokenizer for CPU unit tests (vocab_size=128)."""

    eos_ids = {0}

    def encode(self, text: str) -> list[int]:
        return [(ord(ch) % 126) + 1 for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(max(32, min(126, i))) for i in ids)


def _write_tiny_distill(path: Path, *, split: str = "train") -> Path:
    records = [
        {
            "id": f"train-demo-{i}",
            "kind": "train_task",
            "split": split,
            "family": "refinement",
            "teacher_messages": [
                {"role": "system", "content": "Blood v0.0.28 skill reference: use let, no ::, use .Some/.None."},
                {"role": "user", "content": f"Write helper_{i}(x: u64) -> u64"},
            ],
            "student_messages": [
                {"role": "system", "content": "Tiny Blood anchor."},
                {"role": "user", "content": f"Write helper_{i}(x: u64) -> u64"},
            ],
            "target_completion": f"```blood\npub fn helper_{i}(x: u64) -> u64 {{ x + {i} }}\n```",
        }
        for i in range(2)
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_iter_lora_targets_disjoint_vs_all() -> None:
    pytest.importorskip("torch")
    from blood_bench.dory_torch import DoryConfig, iter_lora_targets

    cfg = DoryConfig()
    disjoint_all = iter_lora_targets(cfg, placement="disjoint", scope="all")
    overlapping_all = iter_lora_targets(cfg, placement="all", scope="all")
    disjoint_rec = iter_lora_targets(cfg, placement="disjoint", scope="recurrent")
    disjoint_bridge = iter_lora_targets(cfg, placement="disjoint", scope="recurrent_bridge")

    # Disjoint placement must NEVER touch any linear_attention (GDP) layer.
    gdp_indices = {i for i, t in enumerate(cfg.layer_types) if t == "linear_attention"}
    for key, _, _ in disjoint_all:
        layer_idx = int(key.split(".")[1])
        assert layer_idx not in gdp_indices

    # Overlapping placement strictly expands disjoint with GDP projections.
    assert len(overlapping_all) > len(disjoint_all)
    assert any(int(k.split(".")[1]) in gdp_indices for k, _, _ in overlapping_all)

    # Recurrent scope restricts strictly to layers 14..37 (32 targets).
    assert len(disjoint_rec) == 32
    for key, _, _ in disjoint_rec:
        layer_idx = int(key.split(".")[1])
        assert cfg.n_input_layers <= layer_idx < cfg.n_input_layers + cfg.n_recurrent_layers

    # Recurrent bridge adds immediate prelude exit (12:A, 13:F) + coda entry (38:F) => 40 targets.
    assert len(disjoint_bridge) == 40
    bridge_layers = {int(k.split(".")[1]) for k, _, _ in disjoint_bridge}
    assert {12, 13, 38}.issubset(bridge_layers)
    assert min(bridge_layers) == 12 and max(bridge_layers) == 38
    assert sum(4 * (in_f + out_f) for _, in_f, out_f in disjoint_bridge) == 1_802_240


def test_dory_train_refuses_non_train_records(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from blood_bench.dory_torch import DoryTorchModel
    from blood_bench.dory_train import DoryTrainConfig, train_dory_adapter

    bad_distill = _write_tiny_distill(tmp_path / "bad.jsonl", split="eval")
    model = DoryTorchModel.tiny(seed=0)
    with pytest.raises(ValueError, match="non-train record"):
        train_dory_adapter(
            model,
            _ByteTokenizer(),
            DoryTrainConfig(
                arm="o",
                out_path=tmp_path / "o.safetensors",
                distill_path=bad_distill,
                loss="ce",
                passes=2,
                epochs=1,
                grad_checkpoint=False,
            ),
        )


def test_dory_train_all_wave1_arms_and_combined_serving(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from blood_bench.dory_server import (
        TorchDoryBackend,
        handle_chat_completion,
        load_safetensors_with_meta,
        parse_adapter_spec,
    )
    from blood_bench.dory_torch import DORY_GDP_SITES, DoryTorchModel
    from blood_bench.dory_train import DoryTrainConfig, train_dory_adapter

    distill = _write_tiny_distill(tmp_path / "distill.jsonl", split="train")
    skill_file = tmp_path / "SKILL.md"
    skill_file.write_text("# Blood v0.0.28\nUse let, no ::, use .Some/.None.\n", encoding="utf-8")

    model = DoryTorchModel.tiny(seed=3)
    base_embed_before = model.embed_tokens.weight.detach().clone()
    tok = _ByteTokenizer()

    # 1. Zero-gradient S0_snapshot
    snap_path = tmp_path / "s0_snapshot.safetensors"
    snap_meta = train_dory_adapter(
        model,
        tok,
        DoryTrainConfig(
            arm="s0_snapshot",
            out_path=snap_path,
            skill_path=skill_file,
            passes=2,
        ),
    )
    assert snap_meta["total_trainable_params"] == 0
    assert "s0_stats" not in snap_meta
    assert snap_meta["s0_params"] == len(DORY_GDP_SITES) * 4 * 4 * 4
    snap_tensors, _ = load_safetensors_with_meta(snap_path)
    assert set(snap_tensors.keys()) == {f"p{s}" for s in DORY_GDP_SITES}

    # 2. Train each Wave 1 arm (both KL and CE covered)
    arms_spec = [
        ("s0", "ce", tmp_path / "s0.safetensors", "s0"),
        ("o", "kl", tmp_path / "o.safetensors", "s_offset"),
        ("s0+o", "kl", tmp_path / "s0_o.safetensors", "bundle"),
        ("d", "ce", tmp_path / "d.safetensors", "lora"),
        ("o+d", "kl", tmp_path / "o_d.safetensors", "bundle"),
        ("s0+o+d", "ce", tmp_path / "s0_o_d.safetensors", "bundle"),
    ]
    for arm, loss_mode, out_p, expected_kind in arms_spec:
        meta = train_dory_adapter(
            model,
            tok,
            DoryTrainConfig(
                arm=arm,
                out_path=out_p,
                distill_path=distill,
                loss=loss_mode,
                passes=2,
                epochs=1,
                grad_accum=1,
                top_k=16,
                lora_rank=2,
                lora_alpha=4.0,
                lora_scope="recurrent",
                grad_checkpoint=False,
                max_seq_len=256,
            ),
        )
        assert meta["adapter_kind"] == expected_kind
        assert out_p.is_file()
        assert out_p.with_suffix(".meta.json").is_file()
        assert meta["total_trainable_params"] > 0
        assert ("s0_stats" in meta) == ("s0" in arm.split("+"))
        assert "s0_init_drift" not in meta

    # Frozen base weights must never be modified by adapter training.
    assert torch.equal(base_embed_before, model.embed_tokens.weight)

    # 3. Serve standalone, bundle, and '+' composite adapters on one TorchDoryBackend
    specs = tuple(
        parse_adapter_spec(s)
        for s in (
            f"snap=s0:{snap_path}",
            f"o_only=s_offset:{tmp_path / 'o.safetensors'}",
            f"d_only=lora:{tmp_path / 'd.safetensors'}",
            f"s0_o_bundle=bundle:{tmp_path / 's0_o.safetensors'}",
            f"o_d_bundle=bundle:{tmp_path / 'o_d.safetensors'}",
            f"o_d_comp=s_offset:{tmp_path / 'o.safetensors'}+lora:{tmp_path / 'd.safetensors'}",
            f"all_comp=s0:{tmp_path / 's0.safetensors'}+s_offset:{tmp_path / 'o.safetensors'}+lora:{tmp_path / 'd.safetensors'}",
        )
    )
    backend = TorchDoryBackend(
        str(tmp_path),
        adapters=specs,
        device="cpu",
        model=model,
        tokenizer=tok,
    )
    for name in ("snap", "o_only", "d_only", "s0_o_bundle", "o_d_bundle", "o_d_comp", "all_comp"):
        status, resp = handle_chat_completion(
            {
                "model": f"dory-k2:{name}",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
                "temperature": 0.0,
            },
            backend,
        )
        assert status == 200
        assert resp["usage"]["completion_tokens"] <= 3


def test_dory_logits_start_and_teacher_cache_and_opencode_sft(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from blood_bench.dory_server import load_safetensors_with_meta
    from blood_bench.dory_torch import DoryTorchModel
    from blood_bench.dory_train import DoryTrainConfig, train_dory_adapter

    model = DoryTorchModel.tiny(seed=5)
    tok = _ByteTokenizer()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    full_logits = model(ids, passes=2)
    sliced_logits = model(ids, passes=2, logits_start=4)
    assert torch.allclose(full_logits[:, 4:, :], sliced_logits, atol=1e-6)

    distill = _write_tiny_distill(tmp_path / "distill.jsonl", split="train")
    cache_path = tmp_path / "teacher_topk.pt"
    meta1 = train_dory_adapter(
        model,
        tok,
        DoryTrainConfig(
            arm="s0",
            out_path=tmp_path / "s0.safetensors",
            distill_path=distill,
            teacher_cache_path=cache_path,
            loss="kl",
            passes=2,
            epochs=1,
            grad_accum=1,
            top_k=16,
            grad_checkpoint=False,
            max_seq_len=256,
        ),
    )
    assert cache_path.is_file()
    assert meta1["teacher_cache_hit"] is False

    meta2 = train_dory_adapter(
        model,
        tok,
        DoryTrainConfig(
            arm="s0+d",
            out_path=tmp_path / "s0_d.safetensors",
            distill_path=distill,
            teacher_cache_path=cache_path,
            init_s0_path=tmp_path / "s0.safetensors",
            loss="kl",
            passes=2,
            epochs=1,
            grad_accum=1,
            top_k=16,
            lora_rank=2,
            lora_scope="recurrent_bridge",
            grad_checkpoint=False,
            max_seq_len=256,
        ),
    )
    assert meta2["teacher_cache_hit"] is True
    assert meta2["adapter_kind"] == "bundle"
    assert meta2["init_s0_sha256"] is not None
    initial, _ = load_safetensors_with_meta(tmp_path / "s0.safetensors")
    trained, _ = load_safetensors_with_meta(tmp_path / "s0_d.safetensors")
    sidecar = json.loads((tmp_path / "s0_d.meta.json").read_text())
    norms = sidecar["s0_stats"]["per_site"]
    drift = sidecar["s0_init_drift"]["per_site"]
    assert norms.keys() == drift.keys() == initial.keys()
    assert sidecar["s0_init_drift"]["mean_rel_delta_l2"] > 0
    for key in initial:
        start = torch.frombuffer(bytearray(initial[key][1]), dtype=torch.float32).double()
        end = torch.frombuffer(bytearray(trained[f"s0.{key}"][1]), dtype=torch.float32).double()
        assert norms[key]["l2"] == pytest.approx(end.norm().item())
        assert drift[key]["rel_delta_l2"] == pytest.approx(((end - start).norm() / start.norm()).item())
        assert drift[key]["cos_vs_init"] == pytest.approx(torch.cosine_similarity(end, start, dim=0).item())

    # Mismatched top_k must fail fast instead of silently loading stale logits.
    with pytest.raises(ValueError, match="metadata mismatch"):
        train_dory_adapter(
            model,
            tok,
            DoryTrainConfig(
                arm="s0",
                out_path=tmp_path / "bad_cache.safetensors",
                distill_path=distill,
                teacher_cache_path=cache_path,
                loss="kl",
                passes=2,
                epochs=1,
                top_k=8,
                grad_checkpoint=False,
                max_seq_len=256,
            ),
        )

    # OpenCode SFT JSONL (`messages`, `split="train"`) trains cleanly on Dory under CE.
    oc = tmp_path / "opencode_sft.jsonl"
    oc.write_text(
        json.dumps(
            {
                "uuid": "oc-dory-1",
                "split": "train",
                "messages": [
                    {"role": "user", "content": "Inspect main.blood before editing."},
                    {"role": "assistant", "content": "<tool_call><function=read></function></tool_call>"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    oc_meta = train_dory_adapter(
        model,
        tok,
        DoryTrainConfig(
            arm="d",
            out_path=tmp_path / "d_oc.safetensors",
            distill_path=oc,
            loss="ce",
            passes=2,
            epochs=1,
            grad_accum=1,
            lora_rank=2,
            lora_scope="recurrent_bridge",
            grad_checkpoint=False,
            max_seq_len=256,
        ),
    )
    assert oc_meta["adapter_kind"] == "lora"
