"""Offline SFT audit including structured actions, paired variants and clean holdouts."""

import json
import sys
from types import SimpleNamespace

import pytest

from blood_bench import opencode_sft as s
from blood_bench.supervision import supervised_turns


class ByteTokenizer:
    @staticmethod
    def encode(text):
        return list(text.encode())


def fixture(i, *, plan=False):
    name = "read" if plan else "edit"
    args = {"filePath": "/workspace/source.py"}
    if not plan:
        args.update(oldString="x", newString="y")
    answer = {"files_to_modify": ["source.py"], "steps": [{"file": "source.py", "summary": "Change x to y"}],
              "verification_cmd": "python3 -m pytest"}
    return {"uuid": f"{name}-{i}", "question": f"Review {name} item {i}",
            "question_category": "architecture_and_design" if plan else "debugging",
            "messages": [
                {"role": "user", "content": f"item {i}"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c", "function": {"name": name, "arguments": json.dumps(args)}}]},
                {"role": "tool", "content": [{"toolCallId": "c", "output": {"type": "text", "value": "seen"}}]},
                {"role": "assistant", "content": json.dumps(answer) if plan else "Done"},
            ]}


def export(path, rows, mode=s.BUILD, **kw):
    return s.export_opencode_slice(
        (("general", r) for r in rows), slice_name=mode, train_out=path / "train",
        holdout_out=path / "hold", tokenizer=ByteTokenizer(), max_seq_len=kw.get("limit", 8192),
        holdout_fraction=kw.get("fraction", 0.25),
    )


def test_hf_loader_split_and_revision(monkeypatch):
    calls = []
    def loader(*args, **kwargs):
        calls.append((args, kwargs))
        return [{"uuid": "1"}]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=loader))
    assert len(list(s.iter_hf_streaming())) == 4
    assert calls == [((s.DEFAULT_DATASET_ID, "default"), {
        "split": split, "streaming": True, "revision": "556d5237acff203f3e1a0be49428634c3606cda2",
    }) for split in s.DEFAULT_SUBSETS]


def test_deterministic_question_groups_and_masks(tmp_path):
    rows = [fixture(i, plan=p) for i in range(50) for p in (True, False)]
    alias = fixture(100, plan=True)
    alias["question"] = " REVIEW   edit item 0 "
    rows += [alias, dict(fixture(1), uuid="variant")]
    # Conflicting questions under one UUID cannot cross splits.
    rows += [dict(fixture(7), uuid="edit-6")]
    seen_groups, seen_uids = set(), set()
    for mode in (s.PLAN, s.BUILD):
        summary = export(tmp_path / mode, rows, mode)
        rev = export(tmp_path / "rev", reversed(rows), mode)
        assert summary.train_sha256 == rev.train_sha256
        assert summary.holdout_sha256 == rev.holdout_sha256
        assert summary.funnel["train_actions"] and summary.funnel["holdout_actions"]
        for path in (summary.train_path, summary.holdout_path):
            for _, row in s.iter_local_jsonl([path]):
                assert not s._has_blood_contamination(row)
                assert row["family_id"] not in seen_groups
                assert row["uuid"] not in seen_uids
                seen_groups.add(row["family_id"])
                seen_uids.add(row["uuid"])
                msgs = row["messages"]
                assert msgs[3]["content"] == "seen"
                assert msgs[2]["tool_calls"][0]["function"]["arguments"]["path"] == "source.py"
                turns = supervised_turns(ByteTokenizer(), row, max_seq_len=8192)
                assert len(turns) == 2
                assert sum(len(t) for _, t in turns) == row["supervised_tokens"]
                assert max(len(p) + len(t) for p, t in turns) == row["max_tokens"]
                action = bytes(turns[0][1]).decode()
                assert ("<function=read>" if mode == s.PLAN else "<function=edit>") in action
                assert "seen" not in action and "filePath" not in action
                assert b"seen" in bytes(turns[-1][0]) and b"seen" not in bytes(turns[-1][1])
    assert len(seen_groups) == 98


def test_rejections_before_publishing(tmp_path):
    bad_arg = fixture(1)
    bad_arg["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{"filePath":"main.blood"}'
    bad_result = fixture(2)
    bad_result["messages"][2]["content"][0]["output"]["value"] = "run blood check"
    no_action = fixture(3)
    no_action["messages"] = no_action["messages"][::3]
    no_action["question_category"] = "architecture_and_design"
    wrong = fixture(4, plan=True)
    wrong["messages"][-1]["content"] = "no plan here"
    rows = [bad_arg, bad_result, no_action, wrong]
    for i, name in enumerate(("edit", "write", "bash", "shell", "question", "todowrite"), 20):
        row = fixture(i, plan=True)
        row["messages"][1]["tool_calls"][0]["function"]["name"] = name
        rows.append(row)
    with pytest.raises(s.EmptySliceError) as err:
        export(tmp_path, rows, s.PLAN)
    assert err.value.funnel == {"input": 10, "blood_contamination": 2, "plan_mutation": 4,
                                "unsupported_tool": 2, "no_actions": 1,
                                "missing_structured_plan": 1, "duplicate_variants": 0, "eligible": 0}
    with pytest.raises(s.EmptySliceError) as err:
        export(tmp_path, [fixture(1)], limit=512)
    assert err.value.funnel["over_token_budget"] == 1
    with pytest.raises(s.EmptySliceError):
        export(tmp_path, [fixture(1)])
    assert not (tmp_path / "train").exists() and not (tmp_path / "hold").exists()


@pytest.mark.parametrize("family", ["dory", "nemotron"])
def test_trainers_count_each_supervised_action(tmp_path, family):
    torch = pytest.importorskip("torch")
    from blood_bench.dory_train import DoryTrainConfig, train_dory_adapter
    from blood_bench.dory_torch import DoryTorchModel
    from blood_bench.nemotron_hooks import TinyNemotronMamba2Model
    from blood_bench.nemotron_train import NemotronTrainConfig, train_nemotron_adapter

    row = dict(fixture(1), split="train")
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(row))
    config = dict(arm="d", loss="ce", distill_path=path, grad_accum=1, epochs=1,
                  out_path=tmp_path / "adapter.safetensors")
    if family == "dory":
        meta = train_dory_adapter(DoryTorchModel.tiny(seed=3), ByteTokenizer(), DoryTrainConfig(**config, passes=1))
    else:
        meta = train_nemotron_adapter(TinyNemotronMamba2Model.create(seed=3), ByteTokenizer(), NemotronTrainConfig(**config))
    assert meta["num_records"] == 1 and meta["supervised_turns"] == 2
    assert meta["epochs_log"][0]["target_tokens"] == sum(
        len(t) for _, t in supervised_turns(ByteTokenizer(), row, max_seq_len=2048)
    )
