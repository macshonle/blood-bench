"""Unit tests for Wave 2 Nemotron 3 Nano trainer (`blood_bench.nemotron_train`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from blood_bench.dory_server import load_safetensors_with_meta
from blood_bench.dory_train import save_safetensors_f32
from blood_bench.nemotron_hooks import TinyNemotronMamba2Model
from blood_bench.nemotron_train import NemotronTrainConfig, train_nemotron_adapter


class _ByteTokenizer:
    def encode(self, text: str) -> list[int]:
        return [b % 128 for b in text.encode("utf-8")]


def _write_blood_distill(path: Path, *, split: str = "train") -> None:
    rows = [
        {
            "id": "train-nem-1",
            "split": split,
            "teacher_messages": [
                {"role": "system", "content": "Blood skill: use i32 and |x| x + 1."},
                {"role": "user", "content": "Add one to x."},
            ],
            "student_messages": [
                {"role": "system", "content": "Write valid Blood."},
                {"role": "user", "content": "Add one to x."},
            ],
            "target_completion": "```blood\nfn add1(x: i32) -> i32 { x + 1 }\n```",
        },
        {
            "id": "train-nem-2",
            "split": split,
            "teacher_messages": [
                {"role": "system", "content": "Blood skill: use i32 and |x| x * 2."},
                {"role": "user", "content": "Double x."},
            ],
            "student_messages": [
                {"role": "system", "content": "Write valid Blood."},
                {"role": "user", "content": "Double x."},
            ],
            "target_completion": "```blood\nfn dbl(x: i32) -> i32 { x * 2 }\n```",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_nemotron_s0_snapshot_and_kl_training(tmp_path: Path) -> None:
    model = TinyNemotronMamba2Model.create(seed=11)
    tok = _ByteTokenizer()
    skill = tmp_path / "SKILL.md"
    skill.write_text("# Blood Skill\nUse i32 and refined bounds.", encoding="utf-8")
    distill = tmp_path / "distill.jsonl"
    _write_blood_distill(distill, split="train")

    # 1. Zero-gradient S0 snapshot
    snap_out = tmp_path / "s0_snap.safetensors"
    snap_meta = train_nemotron_adapter(
        model,
        tok,
        NemotronTrainConfig(arm="s0_snapshot", out_path=snap_out, skill_path=skill),
    )
    assert snap_out.is_file()
    assert snap_meta["total_trainable_params"] == 0
    assert snap_meta["s0_params"] == 3 * (4 * 8 * 16)
    raw, st_meta = load_safetensors_with_meta(snap_out)
    assert st_meta["family"] == "nemotron_h_mamba2"
    assert sorted(raw.keys()) == ["m0", "m2", "m5"]

    # 2. Joint O + layer-disjoint LoRA D with KL loss (writes teacher cache)
    cache_path = tmp_path / "nem_teacher_topk.pt"
    od_out = tmp_path / "o_d.safetensors"
    od_meta = train_nemotron_adapter(
        model,
        tok,
        NemotronTrainConfig(
            arm="o+d",
            out_path=od_out,
            distill_path=distill,
            teacher_cache_path=cache_path,
            loss="kl",
            epochs=3,
            lr=1e-2,
            lora_lr=5e-3,
            grad_accum=1,
            top_k=16,
            lora_rank=4,
            lora_placement="disjoint",
        ),
    )
    assert cache_path.is_file()
    assert od_meta["teacher_cache_hit"] is False
    assert od_out.is_file()
    assert od_meta["adapter_kind"] == "bundle"
    assert od_meta["o_params"] == 3 * (4 * 8 * 16)
    assert od_meta["lora_params"] > 0
    assert od_meta["epochs_log"][-1]["mean_loss"] < od_meta["epochs_log"][0]["mean_loss"]

    # 3. Reuse teacher cache cleanly and warm-start S0 from s0_snapshot for s0+d
    s0d_meta = train_nemotron_adapter(
        model,
        tok,
        NemotronTrainConfig(
            arm="s0+d",
            out_path=tmp_path / "s0_d.safetensors",
            distill_path=distill,
            teacher_cache_path=cache_path,
            init_s0_path=snap_out,
            loss="kl",
            epochs=1,
            lr=1e-2,
            lora_lr=5e-3,
            grad_accum=1,
            top_k=16,
            lora_rank=4,
            lora_placement="disjoint",
        ),
    )
    assert s0d_meta["teacher_cache_hit"] is True
    assert s0d_meta["adapter_kind"] == "bundle"
    assert s0d_meta["init_s0_sha256"] is not None
    final, _ = load_safetensors_with_meta(tmp_path / "s0_d.safetensors")
    sidecar = json.loads((tmp_path / "s0_d.meta.json").read_text())
    norms = sidecar["s0_stats"]["per_site"]
    drift = sidecar["s0_init_drift"]["per_site"]
    assert norms.keys() == drift.keys() == raw.keys()
    for key in raw:
        initial = torch.frombuffer(bytearray(raw[key][1]), dtype=torch.float32).double()
        trained = torch.frombuffer(bytearray(final[f"s0.{key}"][1]), dtype=torch.float32).double()
        assert norms[key]["l2"] == pytest.approx(trained.norm().item())
        assert drift[key]["rel_delta_l2"] == pytest.approx(((trained - initial).norm() / initial.norm()).item())
        assert drift[key]["cos_vs_init"] == pytest.approx(torch.cosine_similarity(trained, initial, dim=0).item())
    for section, metric in (("s0_stats", "l2"), ("s0_init_drift", "rel_delta_l2"), ("s0_init_drift", "cos_vs_init")):
        stats = sidecar[section]
        values = [row[metric] for row in stats["per_site"].values()]
        assert stats["mean_" + metric] == pytest.approx(sum(values) / len(values))
        assert stats["min_" + metric] == min(values)
        assert stats["max_" + metric] == max(values)

    raw_od, _ = load_safetensors_with_meta(od_out)
    # Disjoint placement must not attach LoRA to Mamba layers 0, 2, or 5.
    lora_keys = [k for k in raw_od if k.startswith("lora.")]
    assert lora_keys
    assert not any(k.startswith(("lora.layers.0.", "lora.layers.2.", "lora.layers.5.")) for k in lora_keys)


def test_nemotron_frozen_seed_rejects_matching_offset_tensors(tmp_path):
    data = tmp_path / "train.jsonl"
    _write_blood_distill(data)
    offset = tmp_path / "offset.safetensors"
    states = {k: torch.zeros(4, 8, 16) for k in ("m0", "m2", "m5")}
    save_safetensors_f32(offset, states, {"family": "nemotron_h_mamba2", "adapter_kind": "s_offset"})
    cfg = NemotronTrainConfig(
        arm="d", out_path=tmp_path / "out.safetensors", frozen_s0_path=offset, distill_path=data,
    )
    with pytest.raises(ValueError, match="--frozen-s0"):
        train_nemotron_adapter(TinyNemotronMamba2Model.create(), _ByteTokenizer(), cfg)
    assert not cfg.out_path.exists()


def test_nemotron_opencode_sft_ce_and_non_train_refusal(tmp_path: Path) -> None:
    model = TinyNemotronMamba2Model.create(seed=13)
    tok = _ByteTokenizer()

    # Non-train split must be hard-refused.
    bad = tmp_path / "eval_leak.jsonl"
    _write_blood_distill(bad, split="eval")
    with pytest.raises(ValueError, match="non-train"):
        train_nemotron_adapter(
            model,
            tok,
            NemotronTrainConfig(arm="o", out_path=tmp_path / "bad.safetensors", distill_path=bad, loss="ce"),
        )

    # OpenCode SFT JSONL format (`messages` with `split="train"`) trains cleanly under CE.
    oc = tmp_path / "opencode_train.jsonl"
    oc_rows = [
        {
            "uuid": "oc-1",
            "split": "train",
            "messages": [
                {"role": "user", "content": "Fix off-by-one in sum.py"},
                {"role": "assistant", "content": "Updated range(n + 1) and verified pytest."},
            ],
        },
        {
            "uuid": "oc-2",
            "split": "train",
            "messages": [
                {"role": "user", "content": "Add unit test for parser"},
                {"role": "assistant", "content": "Added test_parser_empty and confirmed green."},
            ],
        },
    ]
    oc.write_text("\n".join(json.dumps(r) for r in oc_rows) + "\n", encoding="utf-8")
    d_out = tmp_path / "d_opencode.safetensors"
    meta = train_nemotron_adapter(
        model,
        tok,
        NemotronTrainConfig(
            arm="d",
            out_path=d_out,
            distill_path=oc,
            loss="ce",
            epochs=3,
            lora_lr=5e-3,
            grad_accum=1,
            lora_rank=4,
            lora_placement="disjoint",
        ),
    )
    assert d_out.is_file()
    assert meta["adapter_kind"] == "lora"
    assert meta["epochs_log"][-1]["mean_ce"] < meta["epochs_log"][0]["mean_ce"]
