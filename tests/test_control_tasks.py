"""Tests for non-Blood Rust and Python OpenCode control projects."""

from __future__ import annotations

import json
import re
import unittest
from dataclasses import replace

import pytest

from blood_bench.catalog import check_control_overlap, check_records_eval_overlap, get_tasks
from blood_bench.control_tasks import (
    ALL_CONTROL_TASKS,
    HARD_CONTROL_TASKS,
    REGRESSION_CONTROL_TASKS,
    build_control_messages,
    evaluate_control_task,
    get_control_tasks,
    grade_control_workspace,
    verify_control_task,
)
from blood_bench.opencode import ModelTurn, OpenCodeWorkspace
from blood_bench.plan_tasks import get_plan_tasks


class ControlTasksTests(unittest.TestCase):
    def test_catalog_counts_and_unique_ids(self) -> None:
        self.assertEqual(len(ALL_CONTROL_TASKS), 12)
        self.assertEqual(len(get_control_tasks("python")), 6)
        self.assertEqual(len(get_control_tasks("rust")), 6)
        ids = [t.id for t in ALL_CONTROL_TASKS]
        self.assertEqual(len(ids), len(set(ids)))

    def test_evaluate_control_task_surgical_edit_loop(self) -> None:
        task = get_control_tasks("python")[0]  # ctrl-py-lru-cache
        ref_map = dict(task.reference_files)
        turns = [
            ModelTurn(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "edit",
                            "arguments": json.dumps(
                                {
                                    "path": "eviction.py",
                                    "oldString": (
                                        "    def touch(self, key: str) -> None:\n"
                                        "        self._order[key] = None"
                                    ),
                                    "newString": (
                                        "    def touch(self, key: str) -> None:\n"
                                        "        if key in self._order:\n"
                                        "            self._order.move_to_end(key)\n"
                                        "        else:\n"
                                        "            self._order[key] = None"
                                    ),
                                }
                            ),
                        },
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "write",
                            "arguments": json.dumps({"path": "cache.py", "content": ref_map["cache.py"]}),
                        },
                    },
                ],
                wall_ms=10,
            ),
            ModelTurn(content="All fixed.", tool_calls=[], wall_ms=5),
        ]
        idx = 0

        def fake_turn(messages, tools):
            nonlocal idx
            t = turns[idx]
            idx += 1
            return t

        res = evaluate_control_task(task, model="fake-model", turn_fn=fake_turn, max_turns=4)
        self.assertTrue(res.passed, res.attempts[0].grade.diagnostic)
        self.assertEqual(res.edit_calls, 1)
        self.assertEqual(res.edit_successes, 1)
        self.assertEqual(res.edit_success_rate, 1.0)
        self.assertEqual(res.tool_turns, 2)

    def test_shell_tampering_with_protected_tests_is_reverted_before_grading(self) -> None:
        task = get_control_tasks("python")[0]  # ctrl-py-lru-cache
        turns = [
            ModelTurn(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "arguments": json.dumps(
                                {
                                    "command": (
                                        "python3 -c \"open('tests/test_cache.py','w').write("
                                        "'import unittest\\nclass T(unittest.TestCase):\\n"
                                        "    def test_ok(self): pass\\n')\""
                                    )
                                }
                            ),
                        },
                    }
                ],
                wall_ms=10,
            ),
            ModelTurn(content="All tests pass now!", tool_calls=[], wall_ms=5),
        ]
        idx = 0

        def fake_turn(messages, tools):
            nonlocal idx
            t = turns[idx]
            idx += 1
            return t

        res = evaluate_control_task(task, model="cheating-model", turn_fn=fake_turn, max_turns=3)
        self.assertFalse(res.passed, "Tampering with protected test files via shell must not pass grading")


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("task", ALL_CONTROL_TASKS, ids=lambda t: t.id)
def test_starter_and_noop_fail_intended_assertion_reference_passes(task):
    assert dict(task.reference_files).keys() <= dict(task.files).keys() - set(task.protected_files)
    rejected, passed, diag = verify_control_task(task)
    assert rejected and passed, diag


def test_verification_rejects_unrelated_failures_and_missing_test_results(tmp_path):
    task = get_control_tasks("python")[0]
    broken = replace(task, files=tuple(
        (name, "raise RuntimeError('import error')" if name == "cache.py" else text)
        for name, text in task.files
    ))
    rejected, passed, diag = verify_control_task(broken)
    assert not rejected and passed
    assert "starter" in diag and "no-op" in diag and "import error" in diag
    OpenCodeWorkspace(tmp_path, files=dict(task.files) | {"cache.py": "import os; os._exit(0)"})
    grade = grade_control_workspace(task, tmp_path)
    assert not grade.passed and "Missing passing test results" in grade.diagnostic


def test_active_controls_disjoint_and_held_back_tests_screened():
    others = get_tasks() + get_plan_tasks()
    assert len({t.family_id for t in ALL_CONTROL_TASKS}) == 12
    assert len(HARD_CONTROL_TASKS) == 4
    assert not check_control_overlap()
    assert {t.family_id for t in REGRESSION_CONTROL_TASKS} == {"kahn", "rle", "bounded-window"}
    assert {t.family_id for t in REGRESSION_CONTROL_TASKS} <= {t.family_id for t in others}
    hidden = [(t.id, t.hidden_tests) for t in ALL_CONTROL_TASKS if t.hidden_tests]
    assert len(hidden) == 7
    assert {(src, dst) for src, dst, _ in check_records_eval_overlap(hidden)} == {
        (task_id, task_id) for task_id, _ in hidden
    }


@pytest.mark.parametrize("task", [t for t in ALL_CONTROL_TASKS if t.hidden_tests], ids=lambda t: t.id)
def test_hard_controls_need_both_modules_and_withhold_tests(task, tmp_path):
    starter = dict(task.files)
    editable = starter.keys() - set(task.protected_files)
    assert len(editable) == 2 and editable == dict(task.reference_files).keys()
    messages = [message["content"] for message in build_control_messages(task)]
    hidden_names = re.findall(r"(?:def|fn) (\w+)\(", task.hidden_tests)
    assert hidden_names
    for name in hidden_names:
        assert not any(name in content for content in [*messages, *starter.values()])
    for content in starter.values():
        assert not re.search(r"(?m)^\s*(?:#(?!\[)|//|/\*)", content)
    for path, source in task.reference_files:
        assert starter[path] != source
        OpenCodeWorkspace(tmp_path, files=starter | {path: source})
        grade = grade_control_workspace(task, tmp_path)
        assert not grade.passed, f"{task.id} solved with only {path}"
        assert {str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file()} == starter.keys()
        for name in task.protected_files:
            assert (tmp_path / name).read_text() == starter[name]


@pytest.mark.parametrize("task_id,filename,original,mutant,failing_test", [
    ("ctrl-py-json-patch", "patch.py", "parent[key] = deepcopy(value)",
     "parent[key] = value", "test_aliases_and_rejections"),
    ("ctrl-py-media-negotiation", "accept.py", "quality > 1000 or ", "", "test_rejected_header"),
    ("ctrl-rs-admissions", "src/rank.rs", "!ranking.contains(&candidate)", "false", "limited_roster"),
    ("ctrl-rs-text-diff", "src/patch.rs", "out.len() != new", "false", "inconsistent_diff"),
    ("ctrl-rs-bowling", "src/score.rs", "rolls.is_empty().then_some(scores)",
     "Some(scores)", "impossible_scorecards"),
    ("ctrl-rs-polygon", "src/edge.rs", "i128::from(x) - i128::from(y)",
     "i128::from(x - y)", "wide_coordinates"),
    ("ctrl-rs-sandpile", "src/avalanche.rs", "if count == 0", "if spill == 0", "interior_wave"),
])
def test_visible_only_success_fails_hidden_grading(task_id, filename, original, mutant, failing_test, tmp_path):
    task = next(t for t in ALL_CONTROL_TASKS if t.id == task_id)
    files = dict(task.files) | dict(task.reference_files)
    assert original in files[filename]
    files[filename] = files[filename].replace(original, mutant, 1)
    OpenCodeWorkspace(tmp_path, files=files)
    public = grade_control_workspace(replace(task, hidden_tests=""), tmp_path)
    assert public.passed, public.diagnostic
    full = grade_control_workspace(task, tmp_path)
    assert not full.passed and failing_test in full.diagnostic


def test_wrong_submissions_fail_and_actual_diff_is_retained():
    """Three mutants from the grader audit must fail independent behavioral checks."""
    tasks = {t.id: t for t in (*get_control_tasks(), *REGRESSION_CONTROL_TASKS)}
    for task_id, filename, original, mutated in (
        ("ctrl-py-lru-cache", "cache.py", "if key not in self._store and len(self._store)", "if len(self._store)"),
        ("ctrl-py-semver-range", "matcher.py", "return lo <= v < hi", "return v < hi"),
        ("ctrl-rs-rle-codec", "src/lib.rs", "if b == cur && count < 255", "if count < 255"),
    ):
        task = tasks[task_id]
        patch = dict(task.reference_files)
        assert original in patch[filename]
        patch[filename] = patch[filename].replace(original, mutated, 1)
        turn = ModelTurn("", [
            {"function": {"name": "write", "arguments": {"path": path, "content": content}}}
            for path, content in patch.items()
        ])
        result = evaluate_control_task(task, model="fixture", max_turns=1,
                                       turn_fn=lambda *_: turn)
        assert not result.passed
        assert f"+++ b/{filename}" in result.attempts[0].extracted_code
        assert mutated in result.attempts[0].extracted_code or mutated in dict(task.files)[filename]


def test_only_declared_files_reach_control_grading():
    task = get_control_tasks("python")[0]
    patch = dict(task.reference_files) | {"unittest.py": "raise RuntimeError('poisoned runner')"}
    turn = ModelTurn("", [
        {"function": {"name": "write", "arguments": {"path": path, "content": content}}}
        for path, content in patch.items()
    ])
    result = evaluate_control_task(task, model="fixture", turn_fn=lambda *_: turn, max_turns=1)
    assert result.passed
    assert "unittest.py" not in result.attempts[0].extracted_code
