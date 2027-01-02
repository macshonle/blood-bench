"""Regressions for state identity, cache compatibility and optimizer weighting."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from blood_bench.dory_train import DoryTrainConfig, load_s0_init_tensors, save_safetensors_f32
from blood_bench.training_checks import teacher_targets, window_size
from scripts.inspect_s0 import _extract_state_tensors


def test_window_weight_matches_average_of_each_actual_microbatch():
    weights = [1 / window_size(i, 467, 4) for i in range(467)]
    assert weights[:-3] == [0.25] * 464
    assert weights[-3:] == [1/3] * 3
    assert [window_size(i, 2, 8) for i in range(2)] == [2, 2]
    with pytest.raises(ValueError):
        window_size(0, 1, 0)


@pytest.mark.parametrize("kind,key", [("s_offset", "p0"), ("bundle", "s_offset.p0")])
def test_wrong_state_component_refused(tmp_path, kind, key):
    path = tmp_path / "offset.safetensors"
    state = torch.ones((2, 3, 4))
    save_safetensors_f32(path, {key: state}, metadata={"adapter_kind": kind})
    assert _extract_state_tensors(path)[2] == "s_offset"
    with pytest.raises(ValueError):
        _extract_state_tensors(path, component="s0")
    with pytest.raises(ValueError):
        load_s0_init_tensors(path, ("p0",), state.shape, torch.device("cpu"))


def test_init_refuses_site_or_architecture_mismatch(tmp_path):
    path = tmp_path / "state.safetensors"
    t = torch.ones((2, 3, 4))
    for family, tensors in [("nemotron_h_mamba2", {"p0": t}), ("dory2", {"p0": t, "p1": t})]:
        save_safetensors_f32(path, tensors, metadata={"adapter_kind": "s0", "family": family})
        with pytest.raises(ValueError):
            load_s0_init_tensors(path, ("p0",), t.shape, torch.device("cpu"))


def test_teacher_cache_identity_and_alignment(tmp_path):
    class Tokenizer:
        chat_template = "template a"

    cfg = DoryTrainConfig(arm="s0", out_path=tmp_path / "s", teacher_cache_path=tmp_path / "cache.pt",
                          top_k=2, kl_temp=1.0)
    model = torch.nn.Linear(2, 2)
    tokenizer = Tokenizer()
    args = dict(model=model, tokenizer=tokenizer, cfg=cfg, family="test", pack_sha256="same",
                teacher=[([1, 2], [3])], student=[([1], [3])],
                compute=lambda: [(torch.tensor([[0, 1]]), torch.tensor([[0., 1.]]))])
    assert not teacher_targets(**args)[1]
    assert teacher_targets(**args)[1]
    # Previously cached logits may have been computed with a partial shared chunk.
    with pytest.raises(ValueError, match="metadata mismatch"):
        teacher_targets(**args, prefill_chunk_size=512)
    for changed in ({"model": torch.nn.Linear(2, 2)}, {"model": torch.nn.Linear(2, 2).double()},
                    {"cfg": replace(cfg, kl_temp=0.5)}, {"student": [([2], [3])]},
                    {"teacher": [([2], [3])]},
                    {"teacher": [([1, 2], [1])], "student": [([1], [1])]}):
        with pytest.raises(ValueError, match="metadata mismatch"):
            teacher_targets(**(args | changed))
    with pytest.raises(ValueError, match="target token mismatch"):
        teacher_targets(**(args | {"teacher": [([1, 2], [4])]}))
    tokenizer.chat_template = "template b"
    with pytest.raises(ValueError, match="metadata mismatch"):
        teacher_targets(**args)
    tokenizer.chat_template = "template a"
    payload = torch.load(cfg.teacher_cache_path, weights_only=True)
    payload["topk"][0][1][0, 0] += 1
    torch.save(payload, cfg.teacher_cache_path)
    with pytest.raises(ValueError, match="payload mismatch"):
        teacher_targets(**args)


def test_snapshot_blocks_heldout_guide_before_accessing_model(tmp_path):
    from blood_bench.catalog import get_tasks
    from blood_bench.dory_train import capture_s0_snapshot
    from blood_bench.nemotron_train import capture_nemotron_s0_snapshot

    for snapshot, kw in [(capture_s0_snapshot, {"passes": 1}), (capture_nemotron_s0_snapshot, {})]:
        with pytest.raises(ValueError, match="overlaps held-out"):
            snapshot(None, None, skill_text=get_tasks()[0].reference_solution,
                     out_path=tmp_path / "snapshot.safetensors", **kw)
