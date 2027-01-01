"""Training, including teacher-only context, must be disjoint from observed tasks."""

import re
import pytest

from blood_bench.catalog import check_records_eval_overlap, get_tasks, heldout_family_ids
from blood_bench.control_tasks import REGRESSION_CONTROL_TASKS, get_control_tasks
from blood_bench.plan_tasks import get_plan_tasks
from blood_bench.runner import export_distill_pack
from blood_bench.schema import Split


def test_family_grouping_and_renamed_kmp():
    tasks = {t.id: t for t in [*get_tasks(), *get_plan_tasks(), *get_control_tasks(), *REGRESSION_CONTROL_TASKS]}
    assert all(task.family_id for task in tasks.values())
    assert tasks["eval-algo-kahn-topo"].family_id == tasks["ctrl-rs-topo-deps"].family_id
    assert tasks["plan-blood-fsm-verify"].family_id == tasks["confirm-fsm-kiln"].family_id
    blocked = {t.id for t in get_tasks(Split.TRAIN) if t.family_id in heldout_family_ids()}
    assert {"train-port-kind", "train-bounded-queue", "train-run-length"} <= blocked
    src = tasks["eval-algo-kmp"].reference_solution
    loop = src[src.index("while k"):src.index("pi[i] = k") + len("pi[i] = k")]
    renamed = re.sub(r"\b(pat|k|i|pi)\b", lambda m: "changed_" + m[0], loop)
    assert ("renamed", "eval-algo-kmp") in {(i, t) for i, t, _ in check_records_eval_overlap([("renamed", renamed)])}


@pytest.mark.parametrize("task", [get_tasks(Split.EVAL)[0], get_tasks(Split.CONFIRM)[0],
                                 get_plan_tasks()[0], get_control_tasks()[0]], ids=lambda t: t.id)
def test_extra_doc_cannot_leak_a_heldout_reference(tmp_path, task):
    skill = tmp_path / "skill"
    skill.write_text("A short guide")
    doc = tmp_path / "extra"
    source = task.reference_solution if hasattr(task, "reference_solution") else "\n".join(dict(task.reference_files).values())
    doc.write_text(source)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="held-out overlap"):
        export_distill_pack(out, skill_path=skill, extra_docs=(doc,))
    assert not out.exists()


def test_mixed_no_anchor_retains_tool_instruction_and_budget(tmp_path):
    pytest.importorskip("torch")
    from blood_bench.catalog import TINY_ANCHOR_OPENCODE
    from blood_bench.dory_train import _encode_example, _load_train_records, _student_messages_for_mode
    from blood_bench.opencode import OPENCODE_TOOLS

    instruction = "Edit main.blood with the edit tool."
    messages = [{"role": "system", "content": TINY_ANCHOR_OPENCODE + "\n\n" + instruction}]
    assert _student_messages_for_mode(messages, "no_anchor")[0]["content"] == instruction
    assert messages[0]["content"].startswith(TINY_ANCHOR_OPENCODE)
    with pytest.raises(ValueError, match="token budget"):
        _encode_example(str, messages, "edit", max_seq_len=256, tools=OPENCODE_TOOLS)
    path = tmp_path / "distill_v3_lang.jsonl"
    path.write_text('{"split":"train","id":"wrong"}')
    with pytest.raises(ValueError, match="modified v3"):
        _load_train_records(path)
