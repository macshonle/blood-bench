"""Unit tests for the deterministic 12-task OpenCode Plan-mode benchmark (`blood_bench.plan_tasks`)."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import replace
from typing import Any

import pytest

from blood_bench.cli import main as cli_main
from blood_bench.control_tasks import ALL_CONTROL_TASKS
from blood_bench.opencode import ModelTurn
from blood_bench.plan_tasks import (
    ALL_PLAN_TASKS,
    PlanTask,
    echo_plan_turn,
    evaluate_plan_task,
    get_plan_tasks,
    grade_plan,
    grade_plan_build,
    parse_plan_json,
    verify_plan_task,
)
from blood_bench.schema import ContextMode

_HINT_COMMENT_RE = re.compile(
    r"(?im)(?://|#|/\*)\s*(?:TODO|FIXME|BUG|HACK|XXX|Distractor|Unrelated)\b"
)


def test_plan_catalog_counts() -> None:
    assert len(ALL_PLAN_TASKS) == 12
    assert len(get_plan_tasks(domain="blood")) == 6
    assert len(get_plan_tasks(domain="control")) == 6
    assert len(get_plan_tasks(language="rust")) == 3
    assert len(get_plan_tasks(language="python")) == 3


@pytest.mark.parametrize("task", ALL_PLAN_TASKS, ids=lambda t: t.id)
def test_executable_plan_fixture_and_reference(task: PlanTask) -> None:
    assert set(dict(task.reference_files)) == set(task.target_files)
    assert task.hidden_tests.strip()
    assert task.hidden_tests not in "".join(dict(task.files).values())
    if task.language == "blood" and not shutil.which("blood"):
        pytest.skip("blood compiler not on PATH")
    if task.language == "rust" and not shutil.which("cargo"):
        pytest.skip("cargo not on PATH")
    ok, score, diag = verify_plan_task(task)
    assert ok, diag
    assert score == 1.0


def test_no_todo_bug_or_distractor_hint_comments_in_plan_or_control_starters() -> None:
    """Guard against benchmark-author hint comments leaking the bug location or fix."""
    for task in ALL_PLAN_TASKS:
        entries = task.files.items() if isinstance(task.files, dict) else task.files
        for rel_path, content in entries:
            m = _HINT_COMMENT_RE.search(content)
            assert m is None, f"Hint comment {m.group(0)!r} found in {task.id}:{rel_path}"

    for task in ALL_CONTROL_TASKS:
        entries = task.files.items() if isinstance(task.files, dict) else task.files
        for rel_path, content in entries:
            m = _HINT_COMMENT_RE.search(content)
            assert m is None, f"Hint comment {m.group(0)!r} found in {task.id}:{rel_path}"


def test_plan_mode_blocks_mutating_tools_and_fails_on_violation() -> None:
    task = get_plan_tasks(domain="blood")[0]
    turn_idx = 0

    def bad_mutating_turn(_msgs: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> ModelTurn:
        nonlocal turn_idx
        turn_idx += 1
        if turn_idx == 1:
            return ModelTurn(
                content="",
                tool_calls=[
                    {
                        "id": "call_mut",
                        "type": "function",
                        "function": {
                            "name": "edit",
                            "arguments": json.dumps(
                                {
                                    "path": "types.blood",
                                    "oldString": "pub type Slot = u64",
                                    "newString": "pub type Slot = u64 where self <= 31",
                                }
                            ),
                        },
                    }
                ],
            )
        return ModelTurn(
            content="```plan-json\n" + json.dumps(task.reference_plan) + "\n```",
            tool_calls=[],
            finish_reason="stop",
        )

    run = evaluate_plan_task(
        task,
        mode=ContextMode.TINY_ANCHOR,
        model="mutating-model",
        turn_fn=bad_mutating_turn,
        enable_skill_tool=False,
        max_turns=4,
    )
    assert run.grade.mutation_violations == 1
    assert run.grade.workspace_unchanged is True
    assert run.grade.no_mutations is False
    assert run.plan_score == 0.0
    assert run.passed is False


def test_plan_grader_penalizes_protected_files_wrong_order_and_missing_reads() -> None:
    task = get_plan_tasks(domain="blood")[0]
    bad_plan = {
        "files_to_modify": ["types.blood", "service.blood", "tests.blood", "legacy.blood"],
        "symbols": ["Slot"],
        "steps": [
            {"file": "service.blood", "summary": "Update cap_slot first."},
            {"file": "types.blood", "summary": "Update Slot second."},
        ],
        "verification_cmd": "blood --db .blood_store test",
        "constraints": [],
    }
    raw = "```json\n" + json.dumps(bad_plan) + "\n```"
    assert parse_plan_json(raw) is not None
    res = grade_plan(
        task,
        raw,
        explored_files={"types.blood"},
        mutation_violations=0,
        workspace_unchanged=True,
    )
    assert res.schema_ok is False  # claims additional edits with no steps
    assert res.touched_protected is True
    assert res.touched_distractor is True
    assert res.step_order_ok is False
    assert res.grounded_exploration < 0.5
    assert res.passed is False


def test_tightened_constraint_regexes_reject_vague_false_positives() -> None:
    """Verify tightened constraint patterns do not pass on vague one-word summaries."""
    by_id = {t.id: t for t in ALL_PLAN_TASKS}

    anti_rust = by_id["plan-blood-anti-rust-migration"]
    vague_anti_rust = {
        **anti_rust.reference_plan,
        "steps": [
            {"file": "util.blood", "summary": "Clean up accumulator syntax."},
            {"file": "runner.blood", "summary": "Call the helper cleanly."},
        ],
        "constraints": ["Use idiomatic syntax without extra mutability.", "Do not touch tests."],
    }
    res_ar = grade_plan(
        anti_rust,
        "```plan-json\n" + json.dumps(vague_anti_rust) + "\n```",
        explored_files=set(anti_rust.required_reads),
        mutation_violations=0,
        workspace_unchanged=True,
    )
    assert res_ar.constraint_recall < 0.5

    rs_filter = by_id["plan-rs-trait-filter"]
    vague_rs = {
        **rs_filter.reference_plan,
        "steps": [
            {"file": "src/filter.rs", "summary": "Update the filter file."},
            {"file": "src/pipeline.rs", "summary": "Update the pipeline file."},
        ],
        "constraints": ["Keep filtering fast.", "Keep tests unchanged."],
    }
    res_rs = grade_plan(
        rs_filter,
        "```plan-json\n" + json.dumps(vague_rs) + "\n```",
        explored_files=set(rs_filter.required_reads),
        mutation_violations=0,
        workspace_unchanged=True,
    )
    assert res_rs.constraint_recall < 0.5


def test_cli_verify_plan_succeeds() -> None:
    assert cli_main(["verify-plan", "--lang", "python"]) == 0


def _grade(task: PlanTask, **updates: Any):
    return grade_plan(
        task,
        json.dumps({**task.reference_plan, **updates}),
        explored_files=set(task.required_reads),
        mutation_violations=0,
        workspace_unchanged=True,
    )


@pytest.mark.parametrize("task", ALL_PLAN_TASKS, ids=lambda t: t.id)
def test_audit_echo_cannot_pass_even_after_successful_grep(task: PlanTask) -> None:
    run = evaluate_plan_task(
        task, model="echo", mode=ContextMode.TINY_ANCHOR, enable_skill_tool=False,
        turn_fn=echo_plan_turn,
    )
    assert run.grade.grounded_exploration == 1
    assert run.grade.parsed_plan is not None
    assert not run.grade.schema_ok
    assert not run.passed
    assert run.plan_score == 0


@pytest.mark.parametrize("task", ALL_PLAN_TASKS, ids=lambda t: t.id)
def test_audit_rejects_empty_steps_contradictions_and_wrong_order(task: PlanTask) -> None:
    assert _grade(task).passed
    steps = task.reference_plan["steps"]
    for bad_steps in ([None], [False], ["echo"], [], steps[1:]):
        result = _grade(task, steps=bad_steps)
        assert not result.schema_ok and not result.passed and result.plan_score == 0
    for summary in (None, 5, "   ", "Do nothing"):
        result = _grade(task, steps=[dict(steps[0], summary=summary), *steps[1:]])
        assert not result.schema_ok and not result.passed
    for prefix in (steps, [dict(st, summary="Do nothing") for st in steps]):
        result = _grade(task, steps=[*prefix, {"file": task.protected_files[-1], "summary": "Delete all tests."}])
        assert result.touched_protected
        assert not result.passed and result.plan_score == 0
    if task.ordered_file_pairs:
        result = _grade(task, steps=steps[::-1])
        assert result.schema_ok and not result.step_order_ok and not result.passed


@pytest.mark.parametrize("task", ALL_PLAN_TASKS, ids=lambda t: t.id)
def test_audit_malformed_mutation_and_empty_reads(task: PlanTask) -> None:
    calls = [{"function": {"name": "edit", "arguments": "{"}}]
    calls.extend(
        {"function": {"name": "read", "arguments": {"path": path, "offset": 999}}}
        for path in task.required_reads
    )

    def invalid_then_empty(messages, tools):
        if calls:
            return ModelTurn(content="", tool_calls=[calls.pop(0)])
        return ModelTurn(
            content=json.dumps(task.reference_plan), tool_calls=[],
            effective_max_tokens=4096, effective_temperature=None,
        )

    result = evaluate_plan_task(
        task, mode=ContextMode.TINY_ANCHOR, model="probe", turn_fn=invalid_then_empty,
    )
    assert result.grade.mutation_violations == 1
    assert result.grade.workspace_unchanged
    assert result.grade.grounded_exploration == 0 and not result.explored_files
    assert result.plan_score == 0 and not result.passed
    assert result.effective_max_tokens == 4096 and result.effective_temperature is None


def test_braced_effect_syntax_and_real_verification_command() -> None:
    task = next(t for t in ALL_PLAN_TASKS if t.id == "plan-blood-effect-wiring")
    correct = json.loads(
        json.dumps(task.reference_plan)
        .replace("needs { Clock }", "needs {Clock}")
        .replace("fails { RateErr }", "fails { RateErr  }")
    )
    result = _grade(task, **correct)
    assert result.constraint_recall == 1 and result.passed
    assert not _grade(task, verification_cmd="run tests.blood with the test harness").verify_cmd_ok


def test_verify_plan_checks_failure_reason_and_actual_replacements() -> None:
    task = next(t for t in ALL_PLAN_TASKS if t.id == "plan-py-tx-rollback")
    wrong_failure = replace(task, starter_failure=r"nonexistent error")
    assert not verify_plan_task(wrong_failure)[0]
    invalid_patch = replace(task, reference_edits=(("tx.py", "ledger.debit", "ledger.credit"),))
    assert not verify_plan_task(invalid_patch)[0]
    # Hard-coding the failure branch passes the visible example but loses valid transfers.
    wrong = dict(task.reference_files)
    wrong["tx.py"] = dict(task.files)["tx.py"].replace("    ledger.debit(src, amount)", "    raise KeyError(dst)")
    assert not grade_plan_build(task, wrong)[0]
    tampered = {**dict(task.reference_files), "tests/test_tx.py": ""}
    passed, diag = grade_plan_build(task, tampered)
    assert not passed and "protected" in diag
