"""Teacher-only context, cache identity and adapter provenance for both trainers."""

import hashlib
import json
from copy import deepcopy

import pytest

from blood_bench import cli
from blood_bench.catalog import get_tasks
from blood_bench.dory_server import load_safetensors_with_meta, render_dory_chat
from blood_bench.training_checks import apply_teacher_manual


def test_manual_rechecks_input_before_training(tmp_path):
    manual = tmp_path / "guide.md"
    records = [{"id": "demo", "teacher_messages": [{"role": "user", "content": "Write a function."}]}]
    manual.write_text("  \n")
    with pytest.raises(ValueError, match="Empty"):
        apply_teacher_manual(records, manual)
    manual.write_text(get_tasks()[0].reference_solution)
    with pytest.raises(ValueError, match="overlaps held-out"):
        apply_teacher_manual(records, manual)
    manual.write_text("A short guide.")
    with pytest.raises(ValueError, match="system message"):
        apply_teacher_manual(records, manual)


@pytest.mark.parametrize("command", ["train-dory", "train-nemotron"])
@pytest.mark.parametrize("arm,loss", [("s0", "ce"), ("s0_snapshot", "kl")])
def test_cli_rejects_manual_without_teacher(tmp_path, capsys, command, arm, loss):
    with pytest.raises(SystemExit) as error:
        cli.main([command, "--model-dir", str(tmp_path), "--arm", arm, "--loss", loss,
                  "--teacher-manual", "guide.md", "--out", str(tmp_path / "model.safetensors")])
    assert error.value.code == 2
    assert "--teacher-manual requires KL distillation" in capsys.readouterr().err


def test_manual_preserves_each_instruction_and_shared_history(tmp_path):
    manual = tmp_path / "TEACHER_MANUAL.md"
    manual.write_text("# Blood guide\n\nReturn values with expressions.\n")
    user = {"role": "user", "content": "Fix the return value."}
    read = {"role": "assistant", "tool_calls": [{"id": "read_1", "function": {"name": "read"}}]}
    result = {"role": "tool", "tool_call_id": "read_1", "content": "fn one() -> u64 { 0 }"}
    records = []
    for header, body in [("Write Blood code.", [user]), ("Emit one edit call.", [user, read, result])]:
        records.append({
            "teacher_messages": [{"role": "system", "content": header + "\n\nOld skill.\n\nExtra doc."}, *body],
            "student_messages": [{"role": "system", "content": "Student anchor."}, *body],
            "target_completion": "replacement",
        })
    original = deepcopy(records)
    assert apply_teacher_manual(records, None) == (original, {})
    updated, _ = apply_teacher_manual(records, manual)
    assert records == original
    for row, source in zip(updated, original, strict=True):
        header = source["teacher_messages"][0]["content"].split("\n\n")[0]
        system = {"role": "system", "content": header + "\n\n" + manual.read_text()}
        assert row == {**source, "teacher_messages": [system, *source["teacher_messages"][1:]]}


@pytest.mark.parametrize("command", ["train-dory", "train-nemotron"])
def test_teacher_manual_cache_and_provenance(tmp_path, monkeypatch, command):
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from blood_bench import dory_train, nemotron_train
    from blood_bench.dory_torch import DoryTorchModel
    from blood_bench.nemotron_hooks import TinyNemotronMamba2Model

    header = "Write a valid Blood function."
    user = {"role": "user", "content": "Return one."}
    teacher = [{"role": "system", "content": header + "\n\nOriginal skill."}, user]
    student = [{"role": "system", "content": "Student anchor."}, user]
    pack = tmp_path / "train.jsonl"
    pack.write_text(json.dumps({
        "id": "train-demo", "split": "train", "target_completion": "fn one() -> u64 { 1 }",
        "teacher_messages": teacher, "student_messages": student,
    }) + "\n")
    manual = tmp_path / "TEACHER_MANUAL.md"
    manual.write_text("# Language guide\n\nUse an expression to return a value.\n")
    out = tmp_path / "trained.safetensors"
    args = [command, "--model-dir", str(tmp_path), "--arm", "o", "--out", str(out),
            "--distill-path", str(pack), "--epochs", "1", "--grad-accum", "1", "--top-k", "8"]

    prompts = []

    class TinyTokenizer:
        def encode(self, text):
            if text.startswith("<|im_start|>"):
                prompts.append(text)
            # Deliberately give every version of the teacher context the same token IDs.
            return [sum(word.encode()) % 128 for word in text.split()[:4]]

    def train_tiny(model_dir, cfg, *, device):
        return train(model, TinyTokenizer(), cfg)

    if command == "train-dory":
        args.extend(["--passes", "1", "--no-grad-checkpoint"])
        model = DoryTorchModel.tiny(seed=7)
        train = dory_train.train_dory_adapter
        monkeypatch.setattr(dory_train, "load_and_train_dory", train_tiny)
    else:
        model = TinyNemotronMamba2Model.create(seed=7)
        train = nemotron_train.train_nemotron_adapter
        monkeypatch.setattr(nemotron_train, "load_and_train_nemotron", train_tiny)

    skill_cache, manual_cache = tmp_path / "skill.pt", tmp_path / "manual.pt"
    skill_args = [*args, "--teacher-cache", str(skill_cache)]
    override = ["--teacher-manual", str(manual)]
    manual_args = [*args, "--teacher-cache", str(manual_cache), *override]
    assert cli.main(skill_args) == 0
    assert prompts == [render_dory_chat(student), render_dory_chat(teacher)]
    with pytest.raises(ValueError, match="metadata mismatch"):
        cli.main([*skill_args, *override])

    prompts.clear()
    assert cli.main(manual_args) == 0
    updated = [{"role": "system", "content": header + "\n\n" + manual.read_text()}, user]
    assert prompts == [render_dory_chat(student), render_dory_chat(updated)]
    skill_key = torch.load(skill_cache, weights_only=True)["meta"]
    manual_key = torch.load(manual_cache, weights_only=True)["meta"]
    digest = hashlib.sha256(manual.read_bytes()).hexdigest()
    assert skill_key["teacher_ids_sha256"] == manual_key["teacher_ids_sha256"]
    assert skill_key["student_ids_sha256"] == manual_key["student_ids_sha256"]
    assert not skill_key.get("teacher_manual_sha256")
    assert manual_key["teacher_manual_sha256"] == digest
    _, metadata = load_safetensors_with_meta(out)
    sidecar = out.with_suffix(".meta.json")
    for info in (metadata, json.loads(sidecar.read_text())):
        assert info["teacher_manual_path"] == str(manual)
        assert info["teacher_manual_sha256"] == digest

    assert cli.main(manual_args) == 0
    assert json.loads(sidecar.read_text())["teacher_cache_hit"] is True
    manual.write_text("An updated guide at the same path.\n")
    with pytest.raises(ValueError, match="metadata mismatch"):
        cli.main(manual_args)
