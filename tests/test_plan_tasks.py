"""Unit tests for the deterministic 12-task OpenCode Plan-mode benchmark (`blood_bench.plan_tasks`)."""

from __future__ import annotations

import json
import re
from typing import Any

from blood_bench.cli import main as cli_main
from blood_bench.control_tasks import ALL_CONTROL_TASKS
from blood_bench.opencode import ModelTurn
from blood_bench.plan_tasks import (
    ALL_PLAN_TASKS,
    evaluate_plan_task,
    get_plan_tasks,
    grade_plan,
    parse_plan_json,
    verify_plan_task,
)
from blood_bench.schema import ContextMode

_HINT_COMMENT_RE = re.compile(
    r"(?im)(?://|#|/\*)\s*(?:TODO|FIXME|BUG|HACK|XXX|Distractor|Unrelated)\b"
)


def test_plan_catalog_counts_and_all_reference_plans_score_perfect() -> None:
    assert len(ALL_PLAN_TASKS) == 12
    assert len(get_plan_tasks(domain="blood")) == 6
    assert len(get_plan_tasks(domain="control")) == 6
    assert len(get_plan_tasks(language="rust")) == 3
    assert len(get_plan_tasks(language="python")) == 3

    for task in ALL_PLAN_TASKS:
        ok, score, diag = verify_plan_task(task)
        assert ok, f"{task.id} reference plan failed: {diag}"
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
    assert res.schema_ok is True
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
    assert cli_main(["verify-plan"]) == 0
