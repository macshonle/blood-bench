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
                                        "        self._order[key] = None\n"
                                        "        # BUG: does not move existing key to the MRU end"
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
