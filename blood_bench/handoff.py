"""Paired plan → build experiment on pristine copies of a single starter tree."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
from collections.abc import Callable
from typing import Any

from .catalog import TINY_ANCHOR_OPENCODE
from .control_tasks import evaluate_build
from .opencode import ModelTurn
from .plan_tasks import PlanTask, PlanTaskRun, echo_plan_turn, evaluate_plan_task, grade_plan_build
from .schema import ContextMode, GradeResult

Builder = Callable[[list[dict[str, Any]], list[dict[str, Any]]], ModelTurn]


def paired_builds(
    task: PlanTask,
    candidate: PlanTaskRun,
    *,
    builder: str,
    turn_fn: Builder,
    max_turns: int,
    seed: int,
    blood_cmd: str = "blood",
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Replay the candidate as emitted, including malformed/failed plans.

    Each builder sees identical starter bytes, tools, decoding policy and turn
    budget. The planner never sees the hidden tests or the builder's changes.
    """
    if candidate.task_id != task.id or not candidate.grade.workspace_unchanged:
        raise ValueError("candidate must come from this task's unchanged workspace")
    echo = evaluate_plan_task(task, model="source-echo", mode=ContextMode.TINY_ANCHOR,
                              turn_fn=echo_plan_turn, enable_skill_tool=False)
    plans = {
        "no_plan": "",
        "echo_plan": echo.raw_plan_response,
        "candidate_plan": candidate.raw_plan_response,
        "reference_plan": "```plan-json\n" + json.dumps(task.reference_plan, indent=2) + "\n```",
    }
    system = ("Solve the task in the current workspace using the available tools. "
              "Only changes to existing editable source files are graded. "
              "Leave tests and manifests unchanged. Run the tests before finishing. "
              "Any supplied plan is advisory.")
    if task.domain == "blood":
        system = TINY_ANCHOR_OPENCODE + "\n\n" + system

    def grade(files: dict[str, str]) -> GradeResult:
        import time
        start = time.monotonic()
        if files.keys() != dict(task.files).keys():
            passed, diagnostic = False, "Missing starter files"
        else:
            passed, diagnostic = grade_plan_build(task, files, blood_cmd=blood_cmd, timeout_s=timeout_s)
        elapsed = int((time.monotonic() - start) * 1000)
        return GradeResult(task.id, passed, passed, None, diagnostic, elapsed, interface_ok=None)

    order = list(plans)
    random.Random(f"{seed}:{task.id}").shuffle(order)
    results = {}
    for name in order:
        prompt = f"Task: {task.title}\n\n{task.prompt}"
        if plans[name]:
            prompt += "\n\nProposed plan:\n" + plans[name]
        run = evaluate_build(
            task, model=builder, turn_fn=turn_fn, max_turns=max_turns,
            timeout_s=timeout_s, blood_cmd=blood_cmd, grade=grade,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        )
        attempt = run.attempts[0]
        planner_cost = candidate.prompt_tokens + candidate.completion_tokens if name == "candidate_plan" else 0
        results[name] = {
            "plan": plans[name], "passed": run.passed, "diff": attempt.extracted_code,
            "total_tokens": planner_cost + attempt.prompt_tokens + attempt.completion_tokens,
            "builder": dataclasses.asdict(run),
        }
    limits = {(r["builder"]["attempts"][0]["effective_max_tokens"],
               r["builder"]["attempts"][0]["effective_temperature"]) for r in results.values()}
    if len(limits) != 1:
        raise ValueError("mismatched builder decoding budgets")
    return {
        "task_id": task.id, "seed": seed, "max_turns": max_turns, "order": order,
        "starter_sha256": hashlib.sha256(json.dumps(task.files).encode()).hexdigest(),
        "arms": results,
        "vs_no_plan": {k: int(v["passed"]) - int(results["no_plan"]["passed"])
                       for k, v in results.items() if k != "no_plan"},
    }
