"""Shared checks for trainable and frozen S0 in the two training commands."""

import hashlib
import json

import pytest

from blood_bench import cli
from blood_bench.training_checks import s0_training_stats, validate_s0_options


@pytest.mark.parametrize("command", ["train-dory", "train-nemotron"])
@pytest.mark.parametrize("arm", ["s0", "s0+o", "s0+d", "s0+o+d", "s0_snapshot", "d"])
def test_invalid_frozen_s0_fails_before_model_load(tmp_path, capsys, command, arm):
    seed, out = tmp_path / "seed.safetensors", tmp_path / "out.safetensors"
    init = seed if arm == "d" else None
    args = [command, "--model-dir", str(tmp_path), "--arm", arm, "--out", str(out), "--frozen-s0", str(seed)]
    if init:
        args.extend(["--init-s0", str(init)])
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert "--frozen-s0" in capsys.readouterr().err
    with pytest.raises(ValueError, match="--frozen-s0"):
        validate_s0_options(arm, init, seed, out)
    assert not out.exists()


def test_frozen_s0_cannot_be_overwritten(tmp_path):
    out = tmp_path / "out.safetensors"
    for seed in (out, out.with_suffix(".meta.json")):
        with pytest.raises(ValueError, match="overwrite"):
            validate_s0_options("d", None, seed, out)


def test_s0_drift_zero_norm_and_aggregation():
    torch = pytest.importorskip("torch")
    v, z = torch.tensor([3., 4.]), torch.zeros(2)
    metrics = s0_training_stats({"a": -v, "b": z, "c": v}, {"a": v, "b": v, "c": z})
    json.dumps(metrics, allow_nan=False)
    stats, drift = metrics["s0_stats"], metrics["s0_init_drift"]
    assert (stats["min_l2"], stats["mean_l2"], stats["max_l2"]) == (0, 10 / 3, 5)
    assert drift["per_site"] == {
        "a": {"rel_delta_l2": 2, "cos_vs_init": -1},
        "b": {"rel_delta_l2": 1, "cos_vs_init": None},
        "c": {"rel_delta_l2": None, "cos_vs_init": None},
    }
    assert drift["mean_rel_delta_l2"] == 1.5
    assert drift["mean_cos_vs_init"] == -1
    undefined = s0_training_stats({"a": z}, {"a": z})["s0_init_drift"]
    assert all(value is None for key, value in undefined.items() if key != "per_site")


@pytest.mark.parametrize("command", ["train-dory", "train-nemotron"])
@pytest.mark.parametrize("arm,kind", [("d", "lora"), ("o", "s_offset"), ("o+d", "bundle")])
def test_frozen_s0_conditions_only_student(tmp_path, monkeypatch, command, arm, kind):
    torch = pytest.importorskip("torch")
    from blood_bench import dory_train, nemotron_train
    from blood_bench.dory_server import DORY_GDP_SITES, load_safetensors_with_meta
    from blood_bench.dory_torch import DoryTorchModel
    from blood_bench.nemotron_hooks import TinyNemotronMamba2Model

    class TinyTokenizer:
        def encode(self, text):
            return [ord(c) % 128 for c in text[:8]]

    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({
        "id": "train-demo", "split": "train", "target_completion": "let x = 1",
        "teacher_messages": [{"role": "user", "content": "Define x with let"}],
        "student_messages": [{"role": "user", "content": "Define x"}],
    }) + "\n")
    seed, out = tmp_path / "seed.safetensors", tmp_path / "trained.safetensors"
    args = [command, "--model-dir", str(tmp_path), "--arm", arm, "--out", str(out),
            "--distill-path", str(data), "--frozen-s0", str(seed), "--epochs", "2",
            "--grad-accum", "1", "--top-k", "16", "--lora-rank", "2"]

    # Replace only checkpoint loading. Exercise CLI parsing, optimization and serialization.
    def train_tiny(model_dir, cfg, *, device):
        return train(model, TinyTokenizer(), cfg)

    if command == "train-dory":
        args.extend(["--passes", "1"])
        model = DoryTorchModel.tiny(seed=7)
        states = {f"p{i}": torch.full((4, 4, 4), 0.25) for i in DORY_GDP_SITES}
        bundle = {f"s0.{k}": v for k, v in states.items()}
        bundle.update({f"s_offset.{k}": -v for k, v in states.items()})
        dory_train.save_safetensors_f32(seed, bundle, {"adapter_kind": "bundle", "family": "dory2"})
        train = dory_train.train_dory_adapter
        monkeypatch.setattr(dory_train, "load_and_train_dory", train_tiny)
        owner, method = model, "forward"
    else:
        model = TinyNemotronMamba2Model.create(seed=11)
        states = {k: torch.full((4, 8, 16), 0.25) for k in ("m0", "m2", "m5")}
        dory_train.save_safetensors_f32(seed, states, {"adapter_kind": "s0", "family": "nemotron_h_mamba2"})
        train = nemotron_train.train_nemotron_adapter
        monkeypatch.setattr(nemotron_train, "load_and_train_nemotron", train_tiny)
        owner, method = nemotron_train, "_forward_logits"

    digest = hashlib.sha256(seed.read_bytes()).hexdigest()
    forward = getattr(owner, method)
    students, teachers = [], []

    def observe(*inputs, **kwargs):
        logits = forward(*inputs, **kwargs)
        if torch.is_grad_enabled():
            students.append(kwargs["s0"])
            if len(students) == 1:
                with torch.no_grad():
                    unseeded = forward(*inputs, **(kwargs | {"s0": None}))
                assert not torch.equal(logits, unseeded)
        else:
            teachers.append(kwargs.get("s0"))
        return logits

    monkeypatch.setattr(owner, method, observe)
    assert cli.main(args) == 0
    assert teachers and all(s is None for s in teachers)
    assert len(students) == 2
    for student in students:
        assert student.keys() == states.keys()
        for key, tensor in student.items():
            assert not tensor.requires_grad and tensor.grad is None
            assert torch.equal(tensor, states[key])
    assert hashlib.sha256(seed.read_bytes()).hexdigest() == digest

    tensors, header = load_safetensors_with_meta(out)
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    for info in (header, meta):
        assert info["frozen_s0_path"] == str(seed)
        assert info["frozen_s0_sha256"] == digest
        assert info["adapter_kind"] == kind
    assert "s0_stats" not in meta and "s0_init_drift" not in meta
    assert meta["s0_params"] == 0
    assert meta["total_trainable_params"] == meta["o_params"] + meta["lora_params"]
    lora = {k for k in tensors if k.startswith("lora.")}
    assert bool(lora) == ("d" in arm)
    if lora:
        assert any(any(tensors[k][1]) for k in lora if k.endswith(".lora_B"))
    prefix = "s_offset." if arm == "o+d" else ""
    assert tensors.keys() - lora == ({prefix + k for k in states} if "o" in arm else set())
