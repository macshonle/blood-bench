"""Tests for the 8-task non-Blood Rust & Python OpenCode control mini-suite."""

from __future__ import annotations

import json
import unittest

from blood_bench.control_tasks import (
    ALL_CONTROL_TASKS,
    evaluate_control_task,
    get_control_tasks,
    verify_control_task,
)
from blood_bench.opencode import ModelTurn


class ControlTasksTests(unittest.TestCase):
    def test_catalog_counts_and_unique_ids(self) -> None:
        self.assertEqual(len(ALL_CONTROL_TASKS), 8)
        self.assertEqual(len(get_control_tasks("python")), 4)
        self.assertEqual(len(get_control_tasks("rust")), 4)
        ids = [t.id for t in ALL_CONTROL_TASKS]
        self.assertEqual(len(ids), len(set(ids)))

    def test_python_control_tasks_starter_fails_and_ref_passes(self) -> None:
        for task in get_control_tasks("python"):
            starter_failed, ref_passed, diag = verify_control_task(task)
            self.assertTrue(starter_failed, f"{task.id}: starter unexpectedly passed")
            self.assertTrue(ref_passed, f"{task.id}: reference failed:\n{diag}")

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


def test_wrong_submissions_fail_and_actual_diff_is_retained():
    """Three mutants from the grader audit must fail independent behavioral checks."""
    tasks = {t.id: t for t in get_control_tasks()}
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
