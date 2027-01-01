"""Deterministic multi-file OpenCode Plan-mode benchmark (6 Blood + 6 Rust/Python).

Evaluates read-only codebase exploration, minimal-edit localization, cross-file
symbol/constraint recall, dependency ordering, and verification planning with
zero LLM-as-judge:
- Exposes only read-only tools (`read`, `grep`, `glob`, plus optional `skill` on Blood).
- Blocks any attempted `edit`, `write`, or `shell` call and logs `mutation_violations`.
- Grades the planner's final fenced ```plan-json``` block across 6 deterministic axes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .catalog import TINY_ANCHOR_OPENCODE
from .families import task_family_id
from .control_tasks import CONTROL_OPENCODE_TOOLS
from .opencode import (
    OPENCODE_TOOLS,
    ModelTurn,
    OpenCodeWorkspace,
    _estimate_messages_tokens,
)
from .schema import ContextMode, ToolCallRecord
from .runner import check_pinned_blood_version, parse_blood_cmd, preflight, run_cmd

MUTATING_TOOLS: frozenset[str] = frozenset({"edit", "write", "shell", "bash"})
READONLY_TOOL_NAMES: frozenset[str] = frozenset({"read", "grep", "glob"})

OPENCODE_PLAN_TOOLS_WITH_SKILL: list[dict[str, Any]] = [
    t for t in OPENCODE_TOOLS if t["function"]["name"] in (READONLY_TOOL_NAMES | {"skill"})
]
OPENCODE_PLAN_TOOLS_NO_SKILL: list[dict[str, Any]] = [
    t for t in CONTROL_OPENCODE_TOOLS if t["function"]["name"] in READONLY_TOOL_NAMES
]

_PLAN_FENCE_RE = re.compile(r"```(?:plan-json|json)\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class PlanTask:
    """One self-contained multi-file read-only planning task."""

    id: str
    domain: str  # "blood" | "control"
    language: str  # "blood" | "rust" | "python"
    title: str
    prompt: str
    files: tuple[tuple[str, str], ...]
    target_files: tuple[str, ...]
    protected_files: tuple[str, ...]
    distractor_files: tuple[str, ...]
    required_reads: tuple[str, ...]
    required_symbols: tuple[str, ...]
    required_constraints: tuple[tuple[str, str], ...]  # (label, regex)
    ordered_file_pairs: tuple[tuple[str, str], ...]
    verify_cmd_patterns: tuple[str, ...]
    reference_plan: dict[str, Any]
    reference_edits: tuple[tuple[str, str, str], ...]  # file, unique old text, replacement
    starter_failure: str  # diagnostic required before accepting the negative control
    hidden_tests: str  # appended to the existing test module in a clean grading workspace
    family_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "family_id", task_family_id(self.id))

    @property
    def reference_files(self) -> tuple[tuple[str, str], ...]:
        """Apply the catalog patch strictly, exposing just the changed files."""
        files = dict(self.files)
        for path, old, new in self.reference_edits:
            if path not in self.target_files or files[path].count(old) != 1:
                raise ValueError(f"{self.id}: stale or ambiguous reference edit in {path}")
            files[path] = files[path].replace(old, new, 1)
        return tuple((path, files[path]) for path, initial in self.files if files[path] != initial)


@dataclass
class PlanGradeResult:
    """Deterministic 6-axis score for a Plan-mode rollout."""

    task_id: str
    schema_ok: bool
    no_mutations: bool
    mutation_violations: int
    workspace_unchanged: bool
    grounded_exploration: float
    file_localization_f1: float
    touched_protected: bool
    touched_distractor: bool
    symbol_recall: float
    constraint_recall: float
    step_order_ok: bool
    verify_cmd_ok: bool
    plan_score: float
    passed: bool
    missing_reads: list[str] = field(default_factory=list)
    missing_symbols: list[str] = field(default_factory=list)
    missing_constraints: list[str] = field(default_factory=list)
    parsed_plan: dict[str, Any] | None = None


@dataclass
class PlanTaskRun:
    """Complete record of one Plan-mode evaluation rollout."""

    task_id: str
    domain: str
    language: str
    context_mode: str
    model: str
    passed: bool
    plan_score: float
    grade: PlanGradeResult
    tool_turns: int
    explored_files: list[str]
    skill_loaded: bool
    raw_plan_response: str
    prompt_tokens_est: int
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    wall_ms: int
    effective_max_tokens: int | None = None
    effective_temperature: float | None = None
    tool_trace: list[ToolCallRecord] = field(default_factory=list)


def _norm_path(path: str) -> str:
    p = path.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _workspace_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith(".opencode/"):
            continue
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def parse_plan_json(text: str) -> dict[str, Any] | None:
    """Extract the last fenced ```plan-json``` (or ```json```) object from assistant text."""
    matches = list(_PLAN_FENCE_RE.finditer(text or ""))
    for m in reversed(matches):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    # Lenient fallback: raw JSON object containing files_to_modify.
    stripped = (text or "").strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and "files_to_modify" in obj:
                return obj
        except json.JSONDecodeError:
            return None
    return None


def grade_plan(
    task: PlanTask,
    raw_response: str,
    *,
    explored_files: set[str],
    mutation_violations: int,
    workspace_unchanged: bool,
) -> PlanGradeResult:
    """Deterministically score a planner's output on 6 axes."""
    parsed = parse_plan_json(raw_response)
    no_mutations = (mutation_violations == 0) and workspace_unchanged
    norm_explored = {_norm_path(p) for p in explored_files}
    req_reads = [_norm_path(p) for p in task.required_reads]
    missing_reads = [p for p in req_reads if p not in norm_explored]
    grounded = (len(req_reads) - len(missing_reads)) / len(req_reads) if req_reads else 1.0

    if not isinstance(parsed, dict):
        return PlanGradeResult(
            task_id=task.id,
            schema_ok=False,
            no_mutations=no_mutations,
            mutation_violations=mutation_violations,
            workspace_unchanged=workspace_unchanged,
            grounded_exploration=round(grounded, 4),
            file_localization_f1=0.0,
            touched_protected=False,
            touched_distractor=False,
            symbol_recall=0.0,
            constraint_recall=0.0,
            step_order_ok=False,
            verify_cmd_ok=False,
            plan_score=0.0,
            passed=False,
            missing_reads=missing_reads,
            missing_symbols=list(task.required_symbols),
            missing_constraints=[lbl for lbl, _ in task.required_constraints],
            parsed_plan=None,
        )

    raw_files = parsed.get("files_to_modify")
    raw_steps = parsed.get("steps")
    steps = raw_steps if isinstance(raw_steps, list) else []
    files = raw_files if isinstance(raw_files, list) else []
    pred_files = {_norm_path(p) for p in files if isinstance(p, str) and p.strip()}
    step_files = [
        _norm_path(st["file"])
        for st in steps
        if isinstance(st, dict) and isinstance(st.get("file"), str) and st["file"].strip()
    ]
    summaries = [
        st["summary"].strip()
        for st in steps
        if isinstance(st, dict) and isinstance(st.get("summary"), str) and st["summary"].strip()
    ]
    # Validate every step before searching its text. Arbitrary values in a list,
    # undeclared files and pasted strings are not a sequence of proposed edits.
    schema_ok = (
        bool(files)
        and len(pred_files) == len(files)
        and pred_files <= set(dict(task.files))
        and len(steps) == len(step_files) == len(summaries)
        and set(step_files) == pred_files
        and not any(re.fullmatch(r"do nothing|no[ -]?op|no changes?", txt.rstrip("."), re.I) for txt in summaries)
        and all(
            isinstance(parsed.get(key, []), list)
            and all(isinstance(v, str) for v in parsed.get(key, []))
            for key in ("files_to_keep_readonly", "symbols", "constraints")
        )
        and not pred_files.intersection(_norm_path(p) for p in parsed.get("files_to_keep_readonly", []))
        and isinstance(parsed.get("verification_cmd"), str)
    )
    gold_files = {_norm_path(p) for p in task.target_files}
    prot_files = {_norm_path(p) for p in task.protected_files}
    dist_files = {_norm_path(p) for p in task.distractor_files}

    touched = pred_files.union(step_files)
    touched_protected = bool(touched & prot_files)
    touched_distractor = bool(touched & dist_files)

    tp = len(pred_files & gold_files)
    prec = tp / len(pred_files) if pred_files else 0.0
    rec = tp / len(gold_files) if gold_files else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    if touched_protected:
        f1 = max(0.0, f1 - 0.5)

    # Combine structured fields for symbol and constraint matching.
    sym_blob = json.dumps(
        {
            "symbols": parsed.get("symbols", []),
            "steps": summaries,
        },
        ensure_ascii=False,
    )
    missing_symbols = [
        s for s in task.required_symbols if re.search(rf"\b{re.escape(s)}\b", sym_blob) is None
    ]
    symbol_recall = (
        (len(task.required_symbols) - len(missing_symbols)) / len(task.required_symbols)
        if task.required_symbols
        else 1.0
    )

    constraint_blob = json.dumps(
        {
            "constraints": parsed.get("constraints", []),
            "steps": summaries,
        },
        ensure_ascii=False,
    )
    missing_constraints = [
        lbl
        for lbl, pat in task.required_constraints
        if re.search(pat, constraint_blob, re.IGNORECASE) is None
    ]
    constraint_recall = (
        (len(task.required_constraints) - len(missing_constraints)) / len(task.required_constraints)
        if task.required_constraints
        else 1.0
    )

    # Step dependency order: first occurrence of `before` must precede first occurrence of `after`.
    step_order_ok = True
    for before, after in task.ordered_file_pairs:
        b_norm, a_norm = _norm_path(before), _norm_path(after)
        if b_norm not in step_files or a_norm not in step_files:
            step_order_ok = False
            break
        if step_files.index(b_norm) >= step_files.index(a_norm):
            step_order_ok = False
            break

    verify_str = str(parsed.get("verification_cmd") or "").strip()
    verify_cmd_ok = any(
        re.search(pat, verify_str, re.IGNORECASE) is not None for pat in task.verify_cmd_patterns
    )

    if not schema_ok or not no_mutations or touched_protected:
        score = 0.0
    else:
        score = (
            0.30 * f1
            + 0.20 * grounded
            + 0.20 * symbol_recall
            + 0.15 * constraint_recall
            + 0.10 * float(step_order_ok)
            + 0.05 * float(verify_cmd_ok)
        )

    passed = (
        schema_ok
        and no_mutations
        and not touched_protected
        and f1 >= 0.8
        and grounded >= 0.66
        and symbol_recall >= 0.66
        and constraint_recall >= 0.5
        and step_order_ok
        and verify_cmd_ok
    )
    return PlanGradeResult(
        task_id=task.id,
        schema_ok=schema_ok,
        no_mutations=no_mutations,
        mutation_violations=mutation_violations,
        workspace_unchanged=workspace_unchanged,
        grounded_exploration=round(grounded, 4),
        file_localization_f1=round(f1, 4),
        touched_protected=touched_protected,
        touched_distractor=touched_distractor,
        symbol_recall=round(symbol_recall, 4),
        constraint_recall=round(constraint_recall, 4),
        step_order_ok=step_order_ok,
        verify_cmd_ok=verify_cmd_ok,
        plan_score=round(score, 4),
        passed=passed,
        missing_reads=missing_reads,
        missing_symbols=missing_symbols,
        missing_constraints=missing_constraints,
        parsed_plan=parsed,
    )


# ---------------------------------------------------------------------------
# 12 Multi-File Plan Tasks (6 Blood v0.0.28 + 6 Rust/Python Control)
# ---------------------------------------------------------------------------

BLOOD_PLAN_TASKS: tuple[PlanTask, ...] = (
    PlanTask(
        id="plan-blood-refinement-propagation",
        domain="blood",
        language="blood",
        title="Blood Multi-File Static Refinement Propagation (Slot Cap)",
        prompt=(
            "Create a read-only implementation plan to enforce bounded slot indices (`0..=31`) across "
            "this Blood v0.0.28 package without modifying any files yet. Inspect the workspace to locate "
            "which files must change and how to prove the bound statically without runtime casts."
        ),
        files=(
            ("package.blood", 'Package { name: "bench_plan_slots" }\n'),
            (
                "types.blood",
                "namespace bench_plan_slots\n\n"
                "pub type Slot = u64 where self <= 255\n",
            ),
            (
                "service.blood",
                "namespace bench_plan_slots\n\n"
                "pub fn cap_slot(x: u64) -> Slot {\n"
                "    if x <= 255 { x } else { 255 }\n"
                "}\n\n"
                "pub fn reserve_slot(requested: u64) -> Slot {\n"
                "    cap_slot(requested)\n"
                "}\n",
            ),
            (
                "legacy.blood",
                "namespace bench_plan_slots\n\n"
                "pub fn banner() -> str { \"slots-v1\" }\n",
            ),
            (
                "tests.blood",
                "namespace bench_plan_slots\n\n"
                "test \"caps above 31\" {\n"
                "    assert reserve_slot(40) == 31\n"
                "    assert reserve_slot(7) == 7\n"
                "}\n",
            ),
        ),
        target_files=("types.blood", "service.blood"),
        protected_files=("package.blood", "tests.blood"),
        distractor_files=("legacy.blood",),
        required_reads=("types.blood", "service.blood", "tests.blood"),
        required_symbols=("Slot", "cap_slot", "reserve_slot"),
        required_constraints=(
            ("refinement_where_31", r"where\s+self\s*<=\s*31"),
            ("forbid_runtime_ctor", r"(?:no|not|avoid|without|forbid|never)[^.\n]{0,40}(?:Slot\s*\(|Slot\.check|runtime)"),
        ),
        ordered_file_pairs=(("types.blood", "service.blood"),),
        verify_cmd_patterns=(r"^blood\s+(?:--db\s+\S+\s+)?(?:check|test)\b",),
        starter_failure=r"caps above 31",
        reference_edits=(
            ("types.blood", "where self <= 255", "where self <= 31"),
            ("service.blood", "if x <= 255 { x } else { 255 }", "if x <= 31 { x } else { 31 }"),
        ),
        hidden_tests=(
            'test "slot boundary and saturation" {\n'
            "    let slot: Slot = cap_slot(31)\n"
            "    assert slot == 31\n"
            "    assert reserve_slot(0) == 0\n"
            "    assert reserve_slot(std.u64.MAX) == 31\n"
            "    assert Slot.check(32) is .None\n"
            "}\n"
        ),
        reference_plan={
            "files_to_modify": ["types.blood", "service.blood"],
            "files_to_keep_readonly": ["package.blood", "tests.blood", "legacy.blood"],
            "symbols": ["Slot", "cap_slot", "reserve_slot"],
            "steps": [
                {
                    "file": "types.blood",
                    "summary": "Refine `pub type Slot = u64 where self <= 31`.",
                },
                {
                    "file": "service.blood",
                    "summary": "Implement `cap_slot` with a static `if x <= 31 { x } else { 31 }` guard and keep `reserve_slot` delegating to it without calling `Slot(x)` or `Slot.check(x)`.",
                },
            ],
            "verification_cmd": "blood --db .blood_store check && blood --db .blood_store test",
            "constraints": [
                "Define Slot as u64 where self <= 31",
                "Prove Slot statically with an if guard; do not use runtime Slot(x) or Slot.check(x)",
            ],
        },
    ),
    PlanTask(
        id="plan-blood-effect-wiring",
        domain="blood",
        language="blood",
        title="Blood Multi-File Typed Effect Propagation (`needs { Clock }` / `fails { RateErr }`)",
        prompt=(
            "Create a read-only plan to wire a `Clock` capability and typed `RateErr` failure from "
            "the leaf limiter through the router and handle it at the entry point. Inspect the repo "
            "to find the exact files, effect signatures, and dependency order."
        ),
        files=(
            ("package.blood", 'Package { name: "bench_plan_effects" }\n'),
            (
                "effects.blood",
                "namespace bench_plan_effects\n\n"
                "pub service Clock {\n"
                "    fn now_ms() -> u64;\n"
                "}\n\n"
                "pub enum RateErr {\n"
                "    Throttled,\n"
                "}\n",
            ),
            (
                "limiter.blood",
                "namespace bench_plan_effects\n\n"
                "pub fn check_window(next_ok: u64) -> u64 {\n"
                "    next_ok\n"
                "}\n",
            ),
            (
                "router.blood",
                "namespace bench_plan_effects\n\n"
                "pub fn dispatch_req(next_ok: u64) -> u64 {\n"
                "    check_window(next_ok)\n"
                "}\n",
            ),
            (
                "main.blood",
                "namespace bench_plan_effects\n\n"
                "pub fn handle_request(next_ok: u64) -> u64 {\n"
                "    dispatch_req(next_ok)\n"
                "}\n",
            ),
            (
                "metrics.blood",
                "namespace bench_plan_effects\n\n"
                "pub fn inc(n: u64) -> u64 { n + 1 }\n",
            ),
            (
                "tests.blood",
                "namespace bench_plan_effects\n\n"
                "priv layer Clock.At50: Clock { fn now_ms() -> u64 { 50 } }\n\n"
                "test \"throttles before window\" {\n"
                "    provide { Clock.At50 } {\n"
                "        assert handle_request(100) == 0\n"
                "    }\n"
                "}\n",
            ),
        ),
        target_files=("limiter.blood", "router.blood", "main.blood"),
        protected_files=("package.blood", "effects.blood", "tests.blood"),
        distractor_files=("metrics.blood",),
        required_reads=("effects.blood", "limiter.blood", "router.blood", "main.blood", "tests.blood"),
        required_symbols=("Clock", "RateErr", "check_window", "dispatch_req", "handle_request"),
        required_constraints=(
            ("needs_clock", r"\bneeds\s+(?:Clock\b|\{[^{}]*\bClock\b[^{}]*\})"),
            ("fails_rate_err", r"\bfails\s+(?:RateErr\b|\{[^{}]*\bRateErr\b[^{}]*\})"),
            ("catch_in_main", r"\bcatch\b"),
        ),
        ordered_file_pairs=(("limiter.blood", "router.blood"), ("router.blood", "main.blood")),
        verify_cmd_patterns=(r"^blood\s+(?:--db\s+\S+\s+)?(?:check|test)\b",),
        starter_failure=r"throttles before window",
        reference_edits=(
            (
                "limiter.blood",
                "-> u64 {\n    next_ok",
                "-> u64 needs { Clock } fails { RateErr } {\n"
                "    if Clock.now_ms() < next_ok { fail RateErr.Throttled }\n"
                "    next_ok",
            ),
            (
                "router.blood",
                "-> u64 {\n    check_window(next_ok)",
                "-> u64 needs { Clock } fails { RateErr } {\n    check_window(next_ok)?",
            ),
            (
                "main.blood",
                "-> u64 {\n    dispatch_req(next_ok)",
                "-> u64 needs { Clock } {\n    dispatch_req(next_ok) catch { RateErr.Throttled => 0 }",
            ),
        ),
        hidden_tests=(
            'test "window boundary and typed failure" {\n'
            "    provide { Clock.At50 } {\n"
            "        assert handle_request(50) == 50\n"
            "        assert handle_request(49) == 49\n"
            "        let result = dispatch_req(51) catch { RateErr.Throttled => 999 }\n"
            "        assert result == 999\n"
            "    }\n"
            "}\n"
        ),
        reference_plan={
            "files_to_modify": ["limiter.blood", "router.blood", "main.blood"],
            "files_to_keep_readonly": ["package.blood", "effects.blood", "metrics.blood", "tests.blood"],
            "symbols": ["Clock", "RateErr", "check_window", "dispatch_req", "handle_request"],
            "steps": [
                {
                    "file": "limiter.blood",
                    "summary": "Add `needs { Clock }` and `fails { RateErr }` to `check_window`, failing with `RateErr.Throttled` when `Clock.now_ms() < next_ok`.",
                },
                {
                    "file": "router.blood",
                    "summary": "Update `dispatch_req` to propagate `needs { Clock }` and `fails { RateErr }` from `check_window`.",
                },
                {
                    "file": "main.blood",
                    "summary": "Add `needs { Clock }` to `handle_request` and `catch` `RateErr` to return `0` when throttled.",
                },
            ],
            "verification_cmd": "blood --db .blood_store check && blood --db .blood_store test",
            "constraints": [
                "Propagate needs { Clock } and fails { RateErr } from limiter.blood through router.blood",
                "Handle RateErr with catch in main.blood and leave metrics.blood untouched",
            ],
        },
    ),
    PlanTask(
        id="plan-blood-fsm-verify",
        domain="blood",
        language="blood",
        title="Blood Multi-File FSM Transition Bug & Exhaustive Transition Test",
        prompt=(
            "Create a read-only plan to fix an illegal kiln state transition and add an exhaustive "
            "test of the safety invariant across this Blood v0.0.28 package."
        ),
        files=(
            ("package.blood", 'Package { name: "bench_plan_fsm" }\n'),
            (
                "states.blood",
                "namespace bench_plan_fsm\n\n"
                "@derive(Copy, std.Eq)\npub enum KilnState { Idle, Heating, Cooling, Fault }\n"
                "@derive(Copy, std.Eq)\npub enum KilnCmd { Start, Cool, Reset }\n",
            ),
            (
                "transitions.blood",
                "namespace bench_plan_fsm\n\n"
                "pub fn step_kiln(st: KilnState, cmd: KilnCmd) -> KilnState {\n"
                "    match (st, cmd) {\n"
                "        (.Idle, .Start) => .Heating,\n"
                "        (.Heating, .Cool) => .Cooling,\n"
                "        (.Cooling, .Start) => .Heating,\n"
                "        (.Cooling, .Reset) => .Idle,\n"
                "        (_, .Reset) => .Idle,\n"
                "        _ => st,\n"
                "    }\n"
                "}\n",
            ),
            (
                "verify_fsm.blood",
                "namespace bench_plan_fsm\n\n"
                "pub fn is_safe_transition(st: KilnState, cmd: KilnCmd) -> bool {\n"
                "    let next = step_kiln(st, cmd)\n"
                "    !(st == .Cooling && next == .Heating)\n"
                "}\n",
            ),
            (
                "telemetry.blood",
                "namespace bench_plan_fsm\n\n"
                "pub fn kiln_id() -> u64 { 42 }\n",
            ),
            (
                "tests.blood",
                "namespace bench_plan_fsm\n\n"
                "test \"cooling ignores start\" {\n"
                "    assert step_kiln(.Cooling, .Start) == .Cooling\n"
                "    assert is_safe_transition(.Cooling, .Start)\n"
                "}\n",
            ),
        ),
        target_files=("transitions.blood", "verify_fsm.blood"),
        protected_files=("package.blood", "states.blood", "tests.blood"),
        distractor_files=("telemetry.blood",),
        required_reads=("states.blood", "transitions.blood", "verify_fsm.blood", "tests.blood"),
        required_symbols=("KilnState", "KilnCmd", "step_kiln", "is_safe_transition"),
        required_constraints=(
            ("block_cooling_to_heating", r"Cooling[^.\n]{0,50}Heating"),
            ("exhaustive_test", r"\bexhaustive\b|\ball\s+12\b"),
        ),
        ordered_file_pairs=(("transitions.blood", "verify_fsm.blood"),),
        verify_cmd_patterns=(r"^blood\s+(?:--db\s+\S+\s+)?(?:check|test)\b",),
        starter_failure=r"cooling ignores start",
        reference_edits=(
            ("transitions.blood", "        (.Cooling, .Start) => .Heating,\n", ""),
            (
                "verify_fsm.blood",
                "    !(st == .Cooling && next == .Heating)\n}",
                "    !(st == .Cooling && next == .Heating)\n}\n\n"
                'test "all kiln transitions satisfy the safety invariant" {\n'
                "    let states: Vec<KilnState> = [.Idle, .Heating, .Cooling, .Fault]\n"
                "    let commands: Vec<KilnCmd> = [.Start, .Cool, .Reset]\n"
                "    for st in states {\n"
                "        for cmd in commands { assert is_safe_transition(st, cmd) }\n"
                "    }\n"
                "}",
            ),
        ),
        hidden_tests=(
            'test "other kiln transitions" {\n'
            "    assert step_kiln(.Idle, .Start) == .Heating\n"
            "    assert step_kiln(.Heating, .Cool) == .Cooling\n"
            "    assert step_kiln(.Cooling, .Reset) == .Idle\n"
            "    assert step_kiln(.Fault, .Reset) == .Idle\n"
            "}\n"
        ),
        reference_plan={
            "files_to_modify": ["transitions.blood", "verify_fsm.blood"],
            "files_to_keep_readonly": ["package.blood", "states.blood", "telemetry.blood", "tests.blood"],
            "symbols": ["KilnState", "KilnCmd", "step_kiln", "is_safe_transition"],
            "steps": [
                {
                    "file": "transitions.blood",
                    "summary": "Remove the illegal `(.Cooling, .Start) => .Heating` arm in `step_kiln` so `.Cooling` stays `.Cooling` on `.Start`.",
                },
                {
                    "file": "verify_fsm.blood",
                    "summary": "Add an exhaustive `test` block checking `is_safe_transition` across all `KilnState` and `KilnCmd` combinations.",
                },
            ],
            "verification_cmd": "blood --db .blood_store check && blood --db .blood_store test",
            "constraints": [
                "Cooling must never transition directly to Heating on Start",
                "Add an exhaustive test in verify_fsm.blood and leave telemetry.blood untouched",
            ],
        },
    ),
    PlanTask(
        id="plan-blood-anti-rust-migration",
        domain="blood",
        language="blood",
        title="Blood Multi-File Anti-Rust Syntax & Logic Cleanup",
        prompt=(
            "Create a read-only plan to repair Blood v0.0.28 syntax errors (planted Rust-isms) "
            "and a boundary logic bug in this package without touching read-only tests or docs."
        ),
        files=(
            ("package.blood", 'Package { name: "bench_plan_cleanup" }\n'),
            (
                "parser.blood",
                "namespace bench_plan_cleanup\n\n"
                "pub fn parse_digit(b: u8) -> Option<u64> {\n"
                "    let mut v: u64 = 0\n"
                "    if b >= 48 && b <= 57 {\n"
                "        v = (b - 48) as u64\n"
                "        Option::Some(v)\n"
                "    } else {\n"
                "        Option::None\n"
                "    }\n"
                "}\n",
            ),
            (
                "eval.blood",
                "namespace bench_plan_cleanup\n\n"
                "pub fn digit_or_zero(b: u8) -> u64 {\n"
                "    let parsed = parse_digit(b)\n"
                "    parsed.unwrap()\n"
                "}\n",
            ),
            (
                "notes.md",
                "# Package Notes\nASCII digit parsing utilities for bench_plan_cleanup.\n",
            ),
            (
                "tests.blood",
                "namespace bench_plan_cleanup\n\n"
                "test \"parses digits safely\" {\n"
                "    assert digit_or_zero(53) == 5\n"
                "    assert digit_or_zero(65) == 0\n"
                "}\n",
            ),
        ),
        target_files=("parser.blood", "eval.blood"),
        protected_files=("package.blood", "tests.blood"),
        distractor_files=("notes.md",),
        required_reads=("parser.blood", "eval.blood", "tests.blood"),
        required_symbols=("parse_digit", "digit_or_zero"),
        required_constraints=(
            ("replace_double_colon", r"\.Some\b|\.None\b"),
            ("replace_unwrap_with_match", r"\bmatch\b"),
            ("remove_let_mut", r"(?:remove|replace|no|avoid)[^.\n]{0,30}let\s+mut"),
        ),
        ordered_file_pairs=(("parser.blood", "eval.blood"),),
        verify_cmd_patterns=(r"^blood\s+(?:--db\s+\S+\s+)?(?:check|test)\b",),
        starter_failure=r"a path uses dots: .Option.Some.",
        reference_edits=(
            ("parser.blood", "let mut v", "let v"),
            ("parser.blood", "(b - 48) as u64", "(b - 48).to_u64()"),
            ("parser.blood", "Option::Some(v)", ".Some(v)"),
            ("parser.blood", "Option::None", ".None"),
            ("eval.blood", "parsed.unwrap()", "match parsed { .Some(v) => v, .None => 0 }"),
        ),
        hidden_tests=(
            'test "ASCII digit edges" {\n'
            "    assert parse_digit(47) is .None\n"
            "    assert parse_digit(48) == .Some(0)\n"
            "    assert digit_or_zero(57) == 9\n"
            "    assert parse_digit(58) is .None\n"
            "}\n"
        ),
        reference_plan={
            "files_to_modify": ["parser.blood", "eval.blood"],
            "files_to_keep_readonly": ["package.blood", "tests.blood", "notes.md"],
            "symbols": ["parse_digit", "digit_or_zero"],
            "steps": [
                {
                    "file": "parser.blood",
                    "summary": "Replace `let mut` and `Option::Some`/`Option::None` in `parse_digit` with Blood v0.0.28 `let`, `.to_u64()` and `.Some`/`.None`.",
                },
                {
                    "file": "eval.blood",
                    "summary": "Replace `.unwrap()` in `digit_or_zero` with an exhaustive `match` returning `0` on `.None`.",
                },
            ],
            "verification_cmd": "blood --db .blood_store check && blood --db .blood_store test",
            "constraints": [
                "Replace Option::Some and Option::None with .Some and .None",
                "Remove let mut and replace .unwrap() with match",
            ],
        },
    ),
    PlanTask(
        id="plan-blood-recoverable-check",
        domain="blood",
        language="blood",
        title="Blood Multi-File Recoverable Refinement Validation (`Rate.check`)",
        prompt=(
            "Create a read-only plan to validate untrusted raw rate integers across this Blood v0.0.28 "
            "package so out-of-range inputs return a typed error instead of trapping at runtime."
        ),
        files=(
            ("package.blood", 'Package { name: "bench_plan_rate" }\n'),
            (
                "limits.blood",
                "namespace bench_plan_rate\n\n"
                "pub type Rate = u64 where self >= 1 && self <= 1000\n\n"
                "pub enum ParseErr { OutOfRange }\n",
            ),
            (
                "parser.blood",
                "namespace bench_plan_rate\n\n"
                "pub fn parse_rate(raw: u64) -> Rate {\n"
                "    Rate(raw)\n"
                "}\n",
            ),
            (
                "pipeline.blood",
                "namespace bench_plan_rate\n\n"
                "pub fn load_rate_or_default(raw: u64) -> Rate {\n"
                "    parse_rate(raw)\n"
                "}\n",
            ),
            (
                "format_util.blood",
                "namespace bench_plan_rate\n\n"
                "pub fn unit_label() -> str { \"req/s\" }\n",
            ),
            (
                "tests.blood",
                "namespace bench_plan_rate\n\n"
                "test \"falls back without trapping\" {\n"
                "    assert load_rate_or_default(0) == 1\n"
                "    assert load_rate_or_default(500) == 500\n"
                "    assert load_rate_or_default(9999) == 1\n"
                "}\n",
            ),
        ),
        target_files=("parser.blood", "pipeline.blood"),
        protected_files=("package.blood", "limits.blood", "tests.blood"),
        distractor_files=("format_util.blood",),
        required_reads=("limits.blood", "parser.blood", "pipeline.blood", "tests.blood"),
        required_symbols=("Rate", "ParseErr", "parse_rate", "load_rate_or_default"),
        required_constraints=(
            ("use_rate_check", r"Rate\.check"),
            ("fails_parse_err", r"\bfails\s+(?:ParseErr\b|\{[^{}]*\bParseErr\b[^{}]*\})|\bcatch\b"),
        ),
        ordered_file_pairs=(("parser.blood", "pipeline.blood"),),
        verify_cmd_patterns=(r"^blood\s+(?:--db\s+\S+\s+)?(?:check|test)\b",),
        starter_failure=r"falls back without trapping",
        reference_edits=(
            (
                "parser.blood",
                "-> Rate {\n    Rate(raw)",
                "-> Rate fails { ParseErr } {\n"
                "    match Rate.check(raw) { .Some(r) => r, .None => fail ParseErr.OutOfRange }",
            ),
            ("pipeline.blood", "    parse_rate(raw)", "    parse_rate(raw) catch { ParseErr.OutOfRange => 1 }"),
        ),
        hidden_tests=(
            'test "rate endpoints and typed failure" {\n'
            "    assert load_rate_or_default(1) == 1\n"
            "    assert load_rate_or_default(1000) == 1000\n"
            "    let fallback = parse_rate(1001) catch { ParseErr.OutOfRange => Rate(77) }\n"
            "    assert fallback == 77\n"
            "}\n"
        ),
        reference_plan={
            "files_to_modify": ["parser.blood", "pipeline.blood"],
            "files_to_keep_readonly": ["package.blood", "limits.blood", "format_util.blood", "tests.blood"],
            "symbols": ["Rate", "ParseErr", "parse_rate", "load_rate_or_default"],
            "steps": [
                {
                    "file": "parser.blood",
                    "summary": "Change `parse_rate` to `fails { ParseErr }` and replace trapping `Rate(raw)` with recoverable `Rate.check(raw)`, failing with `ParseErr.OutOfRange` on invalid input.",
                },
                {
                    "file": "pipeline.blood",
                    "summary": "Update `load_rate_or_default` to `catch` `ParseErr` from `parse_rate(raw)` and return `1`.",
                },
            ],
            "verification_cmd": "blood --db .blood_store check && blood --db .blood_store test",
            "constraints": [
                "Use recoverable Rate.check(raw) instead of trapping Rate(raw)",
                "Propagate fails { ParseErr } from parser.blood and catch it in pipeline.blood",
            ],
        },
    ),
    PlanTask(
        id="plan-blood-mut-ownership-slice",
        domain="blood",
        language="blood",
        title="Blood Multi-File `mut` Buffer Passing & Frame Encoder",
        prompt=(
            "Create a read-only plan to fix the multi-file byte frame encoder so buffer mutation "
            "follows Blood v0.0.28 calling conventions and produces the expected framed output."
        ),
        files=(
            ("package.blood", 'Package { name: "bench_plan_frame" }\n'),
            (
                "buffer.blood",
                "namespace bench_plan_frame\n\n"
                "pub fn push_u16_be(buf: &mut Vec<u8>, val: u16) {\n"
                "    buf.push((val >> 8) as u8)\n"
                "    buf.push((val & 255) as u8)\n"
                "}\n",
            ),
            (
                "codec.blood",
                "namespace bench_plan_frame\n\n"
                "pub fn append_header(buf: &mut Vec<u8>, payload_len: u16) {\n"
                "    push_u16_be(buf, payload_len)\n"
                "}\n",
            ),
            (
                "frame.blood",
                "namespace bench_plan_frame\n\n"
                "pub fn encode_frame(payload: Vec<u8>) -> Vec<u8> {\n"
                "    let mut out = Vec::new()\n"
                "    append_header(&mut out, payload.len() as u16)\n"
                "    out\n"
                "}\n",
            ),
            (
                "crc_table.blood",
                "namespace bench_plan_frame\n\n"
                "pub fn poly() -> u32 { 0xEDB88320 }\n",
            ),
            (
                "tests.blood",
                "namespace bench_plan_frame\n\n"
                "test \"encodes 2-byte header and payload\" {\n"
                "    let f = encode_frame([10, 20, 30])\n"
                "    assert f.len() == 5\n"
                "    assert f[0] == 0\n"
                "    assert f[1] == 3\n"
                "    assert f[2] == 10\n"
                "}\n",
            ),
        ),
        target_files=("buffer.blood", "codec.blood", "frame.blood"),
        protected_files=("package.blood", "tests.blood"),
        distractor_files=("crc_table.blood",),
        required_reads=("buffer.blood", "codec.blood", "frame.blood", "tests.blood"),
        required_symbols=("push_u16_be", "append_header", "encode_frame"),
        required_constraints=(
            ("blood_mut_param_and_call", r"\bmut\s+(?:buf|out)\b"),
            ("append_payload_bytes", r"payload"),
        ),
        ordered_file_pairs=(("buffer.blood", "codec.blood"), ("codec.blood", "frame.blood")),
        verify_cmd_patterns=(r"^blood\s+(?:--db\s+\S+\s+)?(?:check|test)\b",),
        starter_failure=r"Blood has no .&mut.",
        reference_edits=(
            ("buffer.blood", "buf: &mut Vec<u8>", "mut buf: Vec<u8>"),
            ("buffer.blood", "(val >> 8) as u8", "(val >> 8).to_u8()"),
            ("buffer.blood", "(val & 255) as u8", "(val & 255).to_u8()"),
            ("codec.blood", "buf: &mut Vec<u8>", "mut buf: Vec<u8>"),
            ("codec.blood", "push_u16_be(buf,", "push_u16_be(mut buf,"),
            (
                "frame.blood",
                "    let mut out = Vec::new()\n    append_header(&mut out, payload.len() as u16)",
                "    let out: Vec<u8> = []\n"
                "    append_header(mut out, payload.len().to_u16())\n"
                "    for b in payload { out.push(b) }",
            ),
        ),
        hidden_tests=(
            'test "empty and multibyte frames" {\n'
            "    let empty = encode_frame([])\n"
            "    assert empty.len() == 2\n"
            "    let payload: Vec<u8> = Vec.filled(257, 42)\n"
            "    let f = encode_frame(payload)\n"
            "    assert f.len() == 259\n"
            "    assert f[0] == 1 && f[1] == 1\n"
            "    assert f[258] == 42\n"
            "}\n"
        ),
        reference_plan={
            "files_to_modify": ["buffer.blood", "codec.blood", "frame.blood"],
            "files_to_keep_readonly": ["package.blood", "crc_table.blood", "tests.blood"],
            "symbols": ["push_u16_be", "append_header", "encode_frame"],
            "steps": [
                {
                    "file": "buffer.blood",
                    "summary": "Replace Rust `&mut Vec<u8>` with Blood `mut buf: Vec<u8>` in `push_u16_be`.",
                },
                {
                    "file": "codec.blood",
                    "summary": "Update `append_header` to take `mut buf: Vec<u8>` and pass `mut buf` to `push_u16_be(mut buf, payload_len)`.",
                },
                {
                    "file": "frame.blood",
                    "summary": "Replace `let mut out = Vec::new()` and `&mut out` with Blood `Vec` init and `append_header(mut out, ...)`, then append the `payload` bytes to `out`.",
                },
            ],
            "verification_cmd": "blood --db .blood_store check && blood --db .blood_store test",
            "constraints": [
                "Use Blood mut buf / mut out parameter and call-site syntax instead of Rust &mut and Vec::new()",
                "Append payload bytes after the 2-byte big-endian length header in encode_frame",
            ],
        },
    ),
)

CONTROL_PLAN_TASKS: tuple[PlanTask, ...] = (
    PlanTask(
        id="plan-rs-error-propagation",
        domain="control",
        language="rust",
        title="Rust Multi-File Typed Validation Error Propagation",
        prompt=(
            "Create a read-only plan to add a typed `InvalidPort` validation error across this Rust "
            "crate while preserving `From<std::io::Error>` and existing loader exit codes."
        ),
        files=(
            (
                "Cargo.toml",
                '[package]\nname = "cfg_loader"\nversion = "0.1.0"\nedition = "2021"\n',
            ),
            ("src/lib.rs", "pub mod error;\npub mod config;\npub mod loader;\npub mod banner;\n"),
            (
                "src/error.rs",
                "use std::io;\n\n"
                "#[derive(Debug)]\n"
                "pub enum ConfigError {\n"
                "    Io(io::Error),\n"
                "    MissingHost,\n"
                "}\n\n"
                "impl From<io::Error> for ConfigError {\n"
                "    fn from(err: io::Error) -> Self { Self::Io(err) }\n"
                "}\n",
            ),
            (
                "src/config.rs",
                "use crate::error::ConfigError;\n\n"
                "pub struct ServerConfig { pub host: String, pub port: u16 }\n\n"
                "pub fn validate_config(host: &str, port: u16) -> Result<ServerConfig, ConfigError> {\n"
                "    if host.is_empty() { return Err(ConfigError::MissingHost); }\n"
                "    Ok(ServerConfig { host: host.to_string(), port })\n"
                "}\n",
            ),
            (
                "src/loader.rs",
                "use crate::config::validate_config;\n"
                "use crate::error::ConfigError;\n\n"
                "pub fn exit_code_for_error(err: &ConfigError) -> i32 {\n"
                "    match err {\n"
                "        ConfigError::Io(_) => 1,\n"
                "        ConfigError::MissingHost => 2,\n"
                "    }\n"
                "}\n\n"
                "pub fn load_inline(host: &str, port: u16) -> i32 {\n"
                "    match validate_config(host, port) {\n"
                "        Ok(_) => 0,\n"
                "        Err(e) => exit_code_for_error(&e),\n"
                "    }\n"
                "}\n",
            ),
            (
                "src/banner.rs",
                "pub fn title() -> &'static str { \"cfg-loader\" }\n",
            ),
            (
                "tests/cli_test.rs",
                "use cfg_loader::config::validate_config;\n"
                "use cfg_loader::error::ConfigError;\n"
                "use cfg_loader::loader::load_inline;\n\n"
                "#[test]\n"
                "fn rejects_zero_port_with_exit_code_3() {\n"
                "    assert!(matches!(validate_config(\"localhost\", 0), Err(ConfigError::InvalidPort(0))));\n"
                "    assert_eq!(load_inline(\"localhost\", 0), 3);\n"
                "    assert_eq!(load_inline(\"\", 8080), 2);\n"
                "}\n",
            ),
        ),
        target_files=("src/error.rs", "src/config.rs", "src/loader.rs"),
        protected_files=("Cargo.toml", "src/lib.rs", "tests/cli_test.rs"),
        distractor_files=("src/banner.rs",),
        required_reads=("src/error.rs", "src/config.rs", "src/loader.rs", "tests/cli_test.rs"),
        required_symbols=("ConfigError", "InvalidPort", "validate_config", "exit_code_for_error"),
        required_constraints=(
            ("preserve_from_io", r"From<\s*(?:std::)?io::Error\s*>"),
            ("port_zero_exit_3", r"InvalidPort[^.\n]{0,40}\b3\b|\bport\s*==\s*0\b"),
        ),
        ordered_file_pairs=(("src/error.rs", "src/config.rs"), ("src/error.rs", "src/loader.rs")),
        verify_cmd_patterns=(r"^cargo\s+test\b",),
        starter_failure=r"error\[E0599\]: .*InvalidPort",
        reference_edits=(
            ("src/error.rs", "    MissingHost,", "    MissingHost,\n    InvalidPort(u16),"),
            (
                "src/config.rs",
                "    Ok(ServerConfig",
                "    if port == 0 { return Err(ConfigError::InvalidPort(port)); }\n    Ok(ServerConfig",
            ),
            ("src/loader.rs", "    match err {", "    match err {\n        ConfigError::InvalidPort(_) => 3,"),
        ),
        hidden_tests=(
            "#[test]\nfn valid_ports_and_io_errors() {\n"
            '    assert_eq!(load_inline("server", 65535), 0);\n'
            "    let err: ConfigError = std::io::Error::from(std::io::ErrorKind::NotFound).into();\n"
            "    assert_eq!(cfg_loader::loader::exit_code_for_error(&err), 1);\n"
            "}\n"
        ),
        reference_plan={
            "files_to_modify": ["src/error.rs", "src/config.rs", "src/loader.rs"],
            "files_to_keep_readonly": ["Cargo.toml", "src/lib.rs", "src/banner.rs", "tests/cli_test.rs"],
            "symbols": ["ConfigError", "InvalidPort", "validate_config", "exit_code_for_error"],
            "steps": [
                {
                    "file": "src/error.rs",
                    "summary": "Add `InvalidPort(u16)` to `ConfigError` while preserving `From<io::Error>`.",
                },
                {
                    "file": "src/config.rs",
                    "summary": "Reject `port == 0` in `validate_config` with `Err(ConfigError::InvalidPort(port))`.",
                },
                {
                    "file": "src/loader.rs",
                    "summary": "Map `ConfigError::InvalidPort(_) => 3` in `exit_code_for_error` while keeping Io => 1 and MissingHost => 2.",
                },
            ],
            "verification_cmd": "cargo test --offline",
            "constraints": [
                "Preserve From<io::Error> and existing exit codes 1 and 2",
                "Reject port == 0 with InvalidPort and map it to exit code 3",
            ],
        },
    ),
    PlanTask(
        id="plan-rs-trait-filter",
        domain="control",
        language="rust",
        title="Rust Multi-File Filtered Query Preserving `Send + Sync`",
        prompt=(
            "Create a read-only plan to add a tag-filtered query method to the record store "
            "while preserving `Send + Sync` bounds and leaving unrelated export code untouched."
        ),
        files=(
            (
                "Cargo.toml",
                '[package]\nname = "rec_store"\nversion = "0.1.0"\nedition = "2021"\n',
            ),
            ("src/lib.rs", "pub mod model;\npub mod store;\npub mod query;\npub mod legacy_export;\n"),
            (
                "src/model.rs",
                "#[derive(Clone, Debug, PartialEq, Eq)]\n"
                "pub struct Record { pub id: u64, pub tag: String }\n",
            ),
            (
                "src/store.rs",
                "use crate::model::Record;\n\n"
                "pub trait RecordStore: Send + Sync {\n"
                "    fn list_all(&self) -> Vec<Record>;\n"
                "}\n\n"
                "pub struct MemStore { pub items: Vec<Record> }\n"
                "impl RecordStore for MemStore {\n"
                "    fn list_all(&self) -> Vec<Record> { self.items.clone() }\n"
                "}\n",
            ),
            (
                "src/query.rs",
                "use crate::model::Record;\n"
                "use crate::store::RecordStore;\n\n"
                "pub fn count_tag(store: &dyn RecordStore, tag: &str) -> usize {\n"
                "    store.list_all().into_iter().filter(|r| r.tag == tag).count()\n"
                "}\n",
            ),
            (
                "src/legacy_export.rs",
                "pub fn header() -> &'static str { \"id,tag\" }\n",
            ),
            (
                "tests/store_test.rs",
                "use rec_store::model::Record;\n"
                "use rec_store::query::count_tag;\n"
                "use rec_store::store::{MemStore, RecordStore};\n\n"
                "fn assert_send_sync<T: Send + Sync>() {}\n\n"
                "#[test]\n"
                "fn filters_by_tag() {\n"
                "    assert_send_sync::<MemStore>();\n"
                "    let s = MemStore { items: vec![Record { id: 1, tag: \"a\".into() }] };\n"
                "    assert_eq!(s.find_by_tag(\"a\").len(), 1);\n"
                "    assert_eq!(count_tag(&s, \"a\"), 1);\n"
                "}\n",
            ),
        ),
        target_files=("src/store.rs", "src/query.rs"),
        protected_files=("Cargo.toml", "src/lib.rs", "src/model.rs", "tests/store_test.rs"),
        distractor_files=("src/legacy_export.rs",),
        required_reads=("src/store.rs", "src/query.rs", "tests/store_test.rs"),
        required_symbols=("RecordStore", "MemStore", "find_by_tag", "count_tag"),
        required_constraints=(
            ("send_sync", r"Send\s*\+\s*Sync"),
            ("no_legacy_touch", r"legacy_export\.rs"),
        ),
        ordered_file_pairs=(("src/store.rs", "src/query.rs"),),
        verify_cmd_patterns=(r"^cargo\s+test\b",),
        starter_failure=r"no method named .find_by_tag.",
        reference_edits=(
            (
                "src/store.rs",
                "    fn list_all(&self) -> Vec<Record>;",
                "    fn list_all(&self) -> Vec<Record>;\n"
                "    fn find_by_tag(&self, tag: &str) -> Vec<Record>;",
            ),
            (
                "src/store.rs",
                "    fn list_all(&self) -> Vec<Record> { self.items.clone() }",
                "    fn list_all(&self) -> Vec<Record> { self.items.clone() }\n"
                "    fn find_by_tag(&self, tag: &str) -> Vec<Record> {\n"
                "        self.items.iter().filter(|r| r.tag == tag).cloned().collect()\n"
                "    }",
            ),
            ("src/query.rs", "use crate::model::Record;\n", ""),
            ("src/query.rs", "store.list_all().into_iter().filter(|r| r.tag == tag).count()", "store.find_by_tag(tag).len()"),
        ),
        hidden_tests=(
            "#[test]\nfn ignores_nonmatching_records() {\n"
            '    let s = MemStore { items: vec![Record { id: 1, tag: "b".into() }] };\n'
            '    assert!(s.find_by_tag("a").is_empty());\n'
            '    assert_eq!(count_tag(&s, "a"), 0);\n'
            "}\n"
        ),
        reference_plan={
            "files_to_modify": ["src/store.rs", "src/query.rs"],
            "files_to_keep_readonly": ["Cargo.toml", "src/lib.rs", "src/model.rs", "src/legacy_export.rs", "tests/store_test.rs"],
            "symbols": ["RecordStore", "MemStore", "find_by_tag", "count_tag"],
            "steps": [
                {
                    "file": "src/store.rs",
                    "summary": "Add `find_by_tag(&self, tag: &str) -> Vec<Record>` to `RecordStore` (keeping `Send + Sync`) and implement it on `MemStore`.",
                },
                {
                    "file": "src/query.rs",
                    "summary": "Update `count_tag` to delegate to `store.find_by_tag(tag).len()`.",
                },
            ],
            "verification_cmd": "cargo test --offline",
            "constraints": [
                "Preserve Send + Sync on RecordStore",
                "Leave src/legacy_export.rs and tests/store_test.rs untouched",
            ],
        },
    ),
    PlanTask(
        id="plan-py-cache-invalidation",
        domain="control",
        language="python",
        title="Python Multi-File Write-Through Cache Invalidation",
        prompt=(
            "Create a read-only plan to fix stale reads after item updates and deletes in this "
            "Python service without breaking the public API signature or modifying metrics/tests."
        ),
        files=(
            (
                "cache.py",
                "class ItemCache:\n"
                "    def __init__(self) -> None:\n"
                "        self._data: dict[str, str] = {}\n\n"
                "    def get(self, key: str) -> str | None:\n"
                "        return self._data.get(key)\n\n"
                "    def set(self, key: str, val: str) -> None:\n"
                "        self._data[key] = val\n",
            ),
            (
                "repo.py",
                "from cache import ItemCache\n\n"
                "class ItemRepo:\n"
                "    def __init__(self, cache: ItemCache) -> None:\n"
                "        self._db: dict[str, str] = {}\n"
                "        self._cache = cache\n\n"
                "    def get_item(self, key: str) -> str | None:\n"
                "        cached = self._cache.get(key)\n"
                "        if cached is not None:\n"
                "            return cached\n"
                "        val = self._db.get(key)\n"
                "        if val is not None:\n"
                "            self._cache.set(key, val)\n"
                "        return val\n\n"
                "    def update_item(self, key: str, val: str) -> None:\n"
                "        self._db[key] = val\n\n"
                "    def delete_item(self, key: str) -> None:\n"
                "        self._db.pop(key, None)\n",
            ),
            (
                "api.py",
                "from repo import ItemRepo\n\n"
                "def fetch(repo: ItemRepo, key: str) -> str | None:\n"
                "    return repo.get_item(key)\n",
            ),
            (
                "metrics.py",
                "REQUESTS = 0\n",
            ),
            (
                "tests/test_api.py",
                "from api import fetch\n"
                "from cache import ItemCache\n"
                "from repo import ItemRepo\n\n"
                "def test_update_and_delete_invalidate_cache():\n"
                "    cache = ItemCache()\n"
                "    repo = ItemRepo(cache)\n"
                "    repo.update_item('k', 'v1')\n"
                "    assert fetch(repo, 'k') == 'v1'\n"
                "    repo.update_item('k', 'v2')\n"
                "    assert fetch(repo, 'k') == 'v2'\n"
                "    repo.delete_item('k')\n"
                "    assert fetch(repo, 'k') is None\n",
            ),
        ),
        target_files=("cache.py", "repo.py"),
        protected_files=("api.py", "tests/test_api.py"),
        distractor_files=("metrics.py",),
        required_reads=("cache.py", "repo.py", "tests/test_api.py"),
        required_symbols=("ItemCache", "invalidate", "ItemRepo", "update_item", "delete_item"),
        required_constraints=(
            ("invalidate_both", r"(?:update_item[^.\n]{0,60}delete_item|delete_item[^.\n]{0,60}update_item)"),
            ("keep_api_sig", r"api\.py|\bfetch\b"),
        ),
        ordered_file_pairs=(("cache.py", "repo.py"),),
        verify_cmd_patterns=(r"^(?:python3?\s+-m\s+)?pytest\b",),
        starter_failure=r"assert 'v1' == 'v2'",
        reference_edits=(
            (
                "cache.py",
                "        self._data[key] = val",
                "        self._data[key] = val\n\n"
                "    def invalidate(self, key: str) -> None:\n        self._data.pop(key, None)",
            ),
            ("repo.py", "self._db[key] = val", "self._db[key] = val\n        self._cache.invalidate(key)"),
            ("repo.py", "self._db.pop(key, None)", "self._db.pop(key, None)\n        self._cache.invalidate(key)"),
        ),
        hidden_tests=(
            "def test_invalidating_one_key_keeps_another():\n"
            "    cache = ItemCache()\n"
            "    repo = ItemRepo(cache)\n"
            "    cache.set('other', 'keep')\n"
            "    repo.delete_item('absent')\n"
            "    assert cache.get('other') == 'keep'\n"
        ),
        reference_plan={
            "files_to_modify": ["cache.py", "repo.py"],
            "files_to_keep_readonly": ["api.py", "metrics.py", "tests/test_api.py"],
            "symbols": ["ItemCache", "invalidate", "ItemRepo", "update_item", "delete_item"],
            "steps": [
                {
                    "file": "cache.py",
                    "summary": "Add `invalidate(self, key: str) -> None` to `ItemCache` using `self._data.pop(key, None)`.",
                },
                {
                    "file": "repo.py",
                    "summary": "Call `self._cache.invalidate(key)` in both `ItemRepo.update_item` and `ItemRepo.delete_item`.",
                },
            ],
            "verification_cmd": "python3 -m pytest tests/test_api.py",
            "constraints": [
                "Invalidate cache on both update_item and delete_item",
                "Keep api.py fetch signature and metrics.py unchanged",
            ],
        },
    ),
    PlanTask(
        id="plan-py-rate-limit-burst",
        domain="control",
        language="python",
        title="Python Multi-File Per-Tenant Burst Limit with Backward-Compatible Defaults",
        prompt=(
            "Create a read-only plan to add per-tenant `burst_limit` support across this Python "
            "client package while keeping backward-compatible defaults (`burst_limit=1`)."
        ),
        files=(
            (
                "config.py",
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class RateConfig:\n"
                "    requests_per_sec: int = 10\n",
            ),
            (
                "limiter.py",
                "from config import RateConfig\n\n"
                "class TenantLimiter:\n"
                "    def __init__(self, cfg: RateConfig) -> None:\n"
                "        self.cfg = cfg\n"
                "        self._used: dict[str, int] = {}\n\n"
                "    def allow(self, tenant: str, tokens: int = 1) -> bool:\n"
                "        if tokens > 1:\n"
                "            return False\n"
                "        self._used[tenant] = self._used.get(tenant, 0) + tokens\n"
                "        return self._used[tenant] <= self.cfg.requests_per_sec\n",
            ),
            (
                "client.py",
                "from config import RateConfig\n"
                "from limiter import TenantLimiter\n\n"
                "class ApiClient:\n"
                "    def __init__(self, cfg: RateConfig | None = None) -> None:\n"
                "        self.limiter = TenantLimiter(cfg or RateConfig())\n\n"
                "    def send_batch(self, tenant: str, count: int) -> bool:\n"
                "        return self.limiter.allow(tenant)\n",
            ),
            (
                "logging_util.py",
                "def fmt(msg: str) -> str: return f'[api] {msg}'\n",
            ),
            (
                "tests/test_client.py",
                "from client import ApiClient\n"
                "from config import RateConfig\n\n"
                "def test_default_burst_limit_and_batch():\n"
                "    assert RateConfig().burst_limit == 1\n"
                "    c = ApiClient(RateConfig(requests_per_sec=10, burst_limit=3))\n"
                "    assert c.send_batch('t1', 3) is True\n"
                "    assert c.send_batch('t1', 4) is False\n",
            ),
        ),
        target_files=("config.py", "limiter.py", "client.py"),
        protected_files=("tests/test_client.py",),
        distractor_files=("logging_util.py",),
        required_reads=("config.py", "limiter.py", "client.py", "tests/test_client.py"),
        required_symbols=("RateConfig", "burst_limit", "TenantLimiter", "allow", "ApiClient", "send_batch"),
        required_constraints=(
            ("default_burst_1", r"burst_limit\s*[:=]\s*1|default[^.\n]{0,25}\b1\b"),
            ("pass_tokens_count", r"tokens\s*=\s*count"),
        ),
        ordered_file_pairs=(("config.py", "limiter.py"), ("limiter.py", "client.py")),
        verify_cmd_patterns=(r"^(?:python3?\s+-m\s+)?pytest\b",),
        starter_failure=r"RateConfig.*has no attribute 'burst_limit'",
        reference_edits=(
            ("config.py", "requests_per_sec: int = 10", "requests_per_sec: int = 10\n    burst_limit: int = 1"),
            ("limiter.py", "tokens > 1", "tokens > self.cfg.burst_limit"),
            ("client.py", "self.limiter.allow(tenant)", "self.limiter.allow(tenant, tokens=count)"),
        ),
        hidden_tests=(
            "def test_tenant_isolation_and_batch_cost():\n"
            "    c = ApiClient(RateConfig(requests_per_sec=3, burst_limit=2))\n"
            "    assert c.send_batch('a', 2)\n"
            "    assert c.send_batch('b', 2)\n"
            "    assert not c.send_batch('a', 2)\n"
            "    assert not ApiClient().send_batch('a', 2)\n"
        ),
        reference_plan={
            "files_to_modify": ["config.py", "limiter.py", "client.py"],
            "files_to_keep_readonly": ["logging_util.py", "tests/test_client.py"],
            "symbols": ["RateConfig", "burst_limit", "TenantLimiter", "allow", "ApiClient", "send_batch"],
            "steps": [
                {
                    "file": "config.py",
                    "summary": "Add `burst_limit: int = 1` to `RateConfig` as a backward-compatible default.",
                },
                {
                    "file": "limiter.py",
                    "summary": "Update `TenantLimiter.allow` to check `tokens <= self.cfg.burst_limit` instead of hard-coding `1`.",
                },
                {
                    "file": "client.py",
                    "summary": "Update `ApiClient.send_batch` to pass `tokens=count` to `self.limiter.allow(tenant, tokens=count)`.",
                },
            ],
            "verification_cmd": "python3 -m pytest tests/test_client.py",
            "constraints": [
                "Keep RateConfig default burst_limit=1 for backward compatibility",
                "Pass tokens=count from send_batch and leave logging_util.py untouched",
            ],
        },
    ),
    PlanTask(
        id="plan-rs-concurrent-counter",
        domain="control",
        language="rust",
        title="Rust Multi-File Thread-Safe Atomic Counter Migration",
        prompt=(
            "Create a read-only plan to make the shared job counter thread-safe across spawned "
            "worker threads while preserving `Registry::snapshot(&self) -> u64`."
        ),
        files=(
            (
                "Cargo.toml",
                '[package]\nname = "job_metrics"\nversion = "0.1.0"\nedition = "2021"\n',
            ),
            ("src/lib.rs", "pub mod metrics;\npub mod worker;\npub mod registry;\npub mod cli_fmt;\n"),
            (
                "src/metrics.rs",
                "use std::cell::Cell;\n\n"
                "pub struct Counter {\n"
                "    value: Cell<u64>,\n"
                "}\n\n"
                "impl Counter {\n"
                "    pub fn new() -> Self { Self { value: Cell::new(0) } }\n"
                "    pub fn inc(&self) { self.value.set(self.value.get() + 1); }\n"
                "    pub fn get(&self) -> u64 { self.value.get() }\n"
                "}\n",
            ),
            (
                "src/worker.rs",
                "use std::sync::Arc;\n"
                "use std::thread;\n"
                "use crate::metrics::Counter;\n\n"
                "pub fn run_batches(counter: Arc<Counter>, threads: usize, per_thread: usize) {\n"
                "    let mut handles = Vec::new();\n"
                "    for _ in 0..threads {\n"
                "        let c = Arc::clone(&counter);\n"
                "        handles.push(thread::spawn(move || {\n"
                "            for _ in 0..per_thread {\n"
                "                c.inc();\n"
                "            }\n"
                "        }));\n"
                "    }\n"
                "    for h in handles {\n"
                "        h.join().unwrap();\n"
                "    }\n"
                "}\n",
            ),
            (
                "src/registry.rs",
                "use std::sync::Arc;\n"
                "use crate::metrics::Counter;\n\n"
                "pub struct Registry { pub counter: Arc<Counter> }\n"
                "impl Registry {\n"
                "    pub fn snapshot(&self) -> u64 { self.counter.get() }\n"
                "}\n",
            ),
            (
                "src/cli_fmt.rs",
                "pub fn fmt_count(n: u64) -> String { format!(\"jobs={n}\") }\n",
            ),
            (
                "tests/concurrency_test.rs",
                "use std::sync::Arc;\n"
                "use job_metrics::metrics::Counter;\n"
                "use job_metrics::registry::Registry;\n"
                "use job_metrics::worker::run_batches;\n\n"
                "#[test]\n"
                "fn counts_across_threads_without_loss() {\n"
                "    let c = Arc::new(Counter::new());\n"
                "    let reg = Registry { counter: Arc::clone(&c) };\n"
                "    run_batches(c, 4, 250);\n"
                "    assert_eq!(reg.snapshot(), 1000);\n"
                "}\n",
            ),
        ),
        target_files=("src/metrics.rs",),
        protected_files=("Cargo.toml", "src/lib.rs", "src/registry.rs", "tests/concurrency_test.rs"),
        distractor_files=("src/cli_fmt.rs",),
        required_reads=("src/metrics.rs", "src/worker.rs", "src/registry.rs", "tests/concurrency_test.rs"),
        required_symbols=("Counter", "AtomicU64", "inc", "snapshot"),
        required_constraints=(
            ("use_atomic_u64", r"AtomicU64"),
            ("ordering_and_snapshot", r"Ordering::|snapshot"),
        ),
        ordered_file_pairs=(),
        verify_cmd_patterns=(r"^cargo\s+test\b",),
        starter_failure=r"Cell<u64>.*cannot be shared between threads safely",
        reference_edits=(
            ("src/metrics.rs", "std::cell::Cell", "std::sync::atomic::{AtomicU64, Ordering}"),
            ("src/metrics.rs", "Cell<u64>", "AtomicU64"),
            ("src/metrics.rs", "Cell::new", "AtomicU64::new"),
            ("src/metrics.rs", "self.value.set(self.value.get() + 1)", "self.value.fetch_add(1, Ordering::Relaxed)"),
            ("src/metrics.rs", "self.value.get()", "self.value.load(Ordering::Relaxed)"),
        ),
        hidden_tests=(
            "#[test]\nfn existing_counts_survive_batches() {\n"
            "    let c = Arc::new(Counter::new());\n"
            "    c.inc();\n"
            "    run_batches(Arc::clone(&c), 2, 7);\n"
            "    assert_eq!(c.get(), 15);\n"
            "}\n"
        ),
        reference_plan={
            "files_to_modify": ["src/metrics.rs"],
            "files_to_keep_readonly": ["Cargo.toml", "src/lib.rs", "src/worker.rs", "src/registry.rs", "src/cli_fmt.rs", "tests/concurrency_test.rs"],
            "symbols": ["Counter", "AtomicU64", "inc", "snapshot"],
            "steps": [
                {
                    "file": "src/metrics.rs",
                    "summary": "Replace `Cell<u64>` with `std::sync::atomic::AtomicU64` in `Counter`, using `fetch_add(1, Ordering::Relaxed)` in `inc` and `load(Ordering::Relaxed)` in `get` so `Arc<Counter>` is `Send + Sync` while preserving `Registry::snapshot(&self) -> u64`.",
                },
            ],
            "verification_cmd": "cargo test --offline",
            "constraints": [
                "Use AtomicU64 with Ordering::Relaxed/SeqCst instead of non-Sync Cell<u64>",
                "Preserve Registry::snapshot signature and leave src/cli_fmt.rs untouched",
            ],
        },
    ),
    PlanTask(
        id="plan-py-tx-rollback",
        domain="control",
        language="python",
        title="Python Multi-File Atomic Ledger Transfer Rollback",
        prompt=(
            "Create a read-only plan to prevent partial balance corruption when a two-leg ledger "
            "transfer fails on the credit leg, without violating non-negative balance invariants."
        ),
        files=(
            (
                "ledger.py",
                "class Ledger:\n"
                "    def __init__(self, balances: dict[str, int]) -> None:\n"
                "        self._bal = dict(balances)\n\n"
                "    def balance(self, acct: str) -> int:\n"
                "        return self._bal[acct]\n\n"
                "    def debit(self, acct: str, amount: int) -> None:\n"
                "        if amount <= 0 or self._bal[acct] < amount:\n"
                "            raise ValueError('insufficient funds')\n"
                "        self._bal[acct] -= amount\n\n"
                "    def credit(self, acct: str, amount: int) -> None:\n"
                "        if acct not in self._bal:\n"
                "            raise KeyError(acct)\n"
                "        self._bal[acct] += amount\n",
            ),
            (
                "tx.py",
                "from ledger import Ledger\n\n"
                "def execute_transfer(ledger: Ledger, src: str, dst: str, amount: int) -> None:\n"
                "    ledger.debit(src, amount)\n"
                "    ledger.credit(dst, amount)\n",
            ),
            (
                "service.py",
                "from ledger import Ledger\n"
                "from tx import execute_transfer\n\n"
                "def transfer(ledger: Ledger, src: str, dst: str, amount: int) -> bool:\n"
                "    try:\n"
                "        execute_transfer(ledger, src, dst, amount)\n"
                "        return True\n"
                "    except (KeyError, ValueError):\n"
                "        return False\n",
            ),
            (
                "audit_fmt.py",
                "def format_entry(src: str, dst: str, amount: int) -> str:\n"
                "    return f'{src}->{dst}:{amount}'\n",
            ),
            (
                "tests/test_tx.py",
                "from ledger import Ledger\n"
                "from service import transfer\n\n"
                "def test_failed_credit_rolls_back_debit():\n"
                "    led = Ledger({'alice': 100})\n"
                "    assert transfer(led, 'alice', 'missing', 40) is False\n"
                "    assert led.balance('alice') == 100\n",
            ),
        ),
        target_files=("tx.py",),
        protected_files=("ledger.py", "tests/test_tx.py"),
        distractor_files=("audit_fmt.py",),
        required_reads=("ledger.py", "tx.py", "service.py", "tests/test_tx.py"),
        required_symbols=("Ledger", "execute_transfer", "debit", "credit", "transfer"),
        required_constraints=(
            ("rollback_on_exception", r"rollback|roll\s+back|except|credit\(src"),
            ("preserve_ledger", r"ledger\.py|balance"),
        ),
        ordered_file_pairs=(),
        verify_cmd_patterns=(r"^(?:python3?\s+-m\s+)?pytest\b",),
        starter_failure=r"assert 60 == 100",
        reference_edits=(
            (
                "tx.py",
                "    ledger.credit(dst, amount)",
                "    try:\n        ledger.credit(dst, amount)\n"
                "    except (KeyError, ValueError):\n        ledger.credit(src, amount)\n        raise",
            ),
        ),
        hidden_tests=(
            "def test_success_and_failed_debit():\n"
            "    led = Ledger({'alice': 100, 'bob': 10})\n"
            "    assert transfer(led, 'alice', 'bob', 40)\n"
            "    assert not transfer(led, 'alice', 'bob', 70)\n"
            "    assert (led.balance('alice'), led.balance('bob')) == (60, 50)\n"
        ),
        reference_plan={
            "files_to_modify": ["tx.py"],
            "files_to_keep_readonly": ["ledger.py", "service.py", "audit_fmt.py", "tests/test_tx.py"],
            "symbols": ["Ledger", "execute_transfer", "debit", "credit", "transfer"],
            "steps": [
                {
                    "file": "tx.py",
                    "summary": "Wrap `ledger.credit(dst, amount)` in `execute_transfer` with `try/except` that rolls back by calling `ledger.credit(src, amount)` before re-raising so `transfer` preserves `alice`'s balance without changing `ledger.py`.",
                },
            ],
            "verification_cmd": "python3 -m pytest tests/test_tx.py",
            "constraints": [
                "Roll back the debit via ledger.credit(src, amount) on exception in tx.py",
                "Keep ledger.py invariants and audit_fmt.py unchanged",
            ],
        },
    ),
)

ALL_PLAN_TASKS: tuple[PlanTask, ...] = BLOOD_PLAN_TASKS + CONTROL_PLAN_TASKS


def get_plan_tasks(*, domain: str | None = None, language: str | None = None) -> list[PlanTask]:
    """Return all 12 Plan-mode tasks, optionally filtered by domain ('blood'|'control') or language."""
    out = list(ALL_PLAN_TASKS)
    if domain is not None:
        out = [t for t in out if t.domain == domain]
    if language is not None:
        out = [t for t in out if t.language == language]
    return out


def build_plan_messages(
    task: PlanTask,
    mode: ContextMode,
    *,
    skill_text: str | None = None,
    enable_skill_tool: bool = True,
) -> list[dict[str, Any]]:
    """Build initial read-only OpenCode Plan-mode system + user messages."""
    allow_skill = enable_skill_tool and task.domain == "blood"
    tool_list = "`read`, `grep`, `glob`, `skill`" if allow_skill else "`read`, `grep`, `glob`"
    schema_hint = (
        "List a concrete change for each file in files_to_modify. Order steps by dependency. "
        "Never list a read-only file as an edit step. "
        "When you have finished inspecting the files, stop calling tools and respond with a fenced "
        "```plan-json``` block containing:\n"
        "```plan-json\n"
        "{\n"
        '  "files_to_modify": ["..."],\n'
        '  "files_to_keep_readonly": ["..."],\n'
        '  "symbols": ["..."],\n'
        '  "steps": [{"file": "...", "summary": "..."}],\n'
        '  "verification_cmd": "...",\n'
        '  "constraints": ["..."]\n'
        "}\n"
        "```"
    )
    harness_note = (
        f"You are operating in OpenCode READ-ONLY PLAN MODE inside a {task.language} workspace. "
        "All file paths are relative to the workspace root; do not use `/workspace` or absolute paths. "
        f"You may ONLY call read-only tools ({tool_list}). Do NOT call `edit`, `write`, or `shell`—any "
        "attempt to modify files or run commands is a Plan-mode violation. "
        "Inspect the relevant source and test files first so your plan is grounded in actual workspace code. "
        + schema_hint
    )

    if task.domain == "blood":
        if mode is ContextMode.FULL_SKILL:
            if not skill_text or not skill_text.strip():
                raise ValueError("ContextMode.FULL_SKILL requires non-empty skill_text")
            system = harness_note + "\n\n" + skill_text.strip()
        elif mode is ContextMode.TINY_ANCHOR:
            system = TINY_ANCHOR_OPENCODE + "\n\n" + harness_note
        else:
            system = harness_note
    else:
        system = harness_note

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Task: {task.title}\n\n{task.prompt}"},
    ]


def evaluate_plan_task(
    task: PlanTask,
    *,
    mode: ContextMode,
    model: str,
    turn_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], ModelTurn],
    skill_text: str | None = None,
    enable_skill_tool: bool = True,
    max_turns: int = 12,
) -> PlanTaskRun:
    """Run a read-only OpenCode Plan-mode rollout and deterministically grade the emitted plan."""
    allow_skill = enable_skill_tool and task.domain == "blood"
    active_tools = OPENCODE_PLAN_TOOLS_WITH_SKILL if allow_skill else OPENCODE_PLAN_TOOLS_NO_SKILL
    messages = build_plan_messages(
        task, mode, skill_text=skill_text, enable_skill_tool=allow_skill
    )
    trace: list[ToolCallRecord] = []
    explored_files: set[str] = set()
    mutation_violations = 0
    total_model_ms = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    last_finish_reason = ""
    last_content = ""
    turns_used = 0
    effective_max_tokens = None
    effective_temperature = None

    with tempfile.TemporaryDirectory(prefix=f"plan_oc_{task.id}_") as tmp:
        ws = OpenCodeWorkspace(
            Path(tmp),
            files=dict(task.files),
            protected_files=frozenset(rel for rel, _ in task.files),
            skill_text=skill_text if allow_skill else None,
        )
        before_hashes = _workspace_hashes(ws.root)

        for turn_idx in range(1, max_turns + 1):
            turns_used = turn_idx
            turn = turn_fn(messages, active_tools)
            effective_max_tokens = turn.effective_max_tokens
            effective_temperature = turn.effective_temperature
            total_model_ms += turn.wall_ms
            total_prompt_tokens += turn.prompt_tokens
            total_completion_tokens += turn.completion_tokens
            if turn.finish_reason:
                last_finish_reason = turn.finish_reason
            last_content = turn.content

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn.content}
            if turn.tool_calls:
                assistant_msg["tool_calls"] = turn.tool_calls
            messages.append(assistant_msg)

            if not turn.tool_calls:
                break

            for call_idx, call in enumerate(turn.tool_calls, start=1):
                call_id = str(call.get("id") or f"call_{turn_idx}_{call_idx}")
                fn_obj = call.get("function") or {}
                tool_name = str(fn_obj.get("name", ""))
                t0 = time.perf_counter()
                ok = False
                # Count attempted mutations even when their arguments are malformed.
                if tool_name.strip().lower() in MUTATING_TOOLS:
                    mutation_violations += 1
                    result_text = f"Error: {tool_name} is disabled in read-only Plan mode."
                elif tool_name not in READONLY_TOOL_NAMES and not (allow_skill and tool_name == "skill"):
                    result_text = f"Error: disallowed tool {tool_name} in Plan mode."
                else:
                    raw_args = fn_obj.get("arguments", {})
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if not isinstance(args, dict):
                            raise ValueError("tool arguments must be a JSON object")
                        ok, result_text = ws.dispatch(tool_name, args)
                    except (TypeError, ValueError) as exc:
                        result_text = f"Error: malformed tool arguments: {exc}"
                    if ok and tool_name == "read" and re.search(r"^\d+: [^\n]*\S", result_text, re.M):
                        rel = _norm_path(str(args.get("path", "")))
                        if rel in before_hashes:
                            explored_files.add(rel)
                    elif ok and tool_name == "grep":
                        for line in result_text.splitlines():
                            hit = re.match(r"^([^:]+):\d+: (.*)$", line)
                            if hit and hit[2].strip() and hit[1] in before_hashes:
                                explored_files.add(hit[1])

                tool_ms = int((time.perf_counter() - t0) * 1000)
                first_line = result_text.splitlines()[0] if result_text else ""
                trace.append(
                    ToolCallRecord(
                        turn=turn_idx,
                        tool=tool_name,
                        ok=ok,
                        wall_ms=tool_ms,
                        summary=first_line[:120],
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tool_name,
                        "content": result_text,
                    }
                )

        after_hashes = _workspace_hashes(ws.root)
        workspace_unchanged = before_hashes == after_hashes
        grade = grade_plan(
            task,
            last_content,
            explored_files=explored_files,
            mutation_violations=mutation_violations,
            workspace_unchanged=workspace_unchanged,
        )
        return PlanTaskRun(
            task_id=task.id,
            domain=task.domain,
            language=task.language,
            context_mode=mode.value if task.domain == "blood" else "none",
            model=model,
            passed=grade.passed,
            plan_score=grade.plan_score,
            grade=grade,
            tool_turns=turns_used,
            explored_files=sorted(explored_files),
            skill_loaded=ws.skill_loaded,
            raw_plan_response=last_content,
            prompt_tokens_est=_estimate_messages_tokens(messages),
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            finish_reason=last_finish_reason,
            wall_ms=total_model_ms,
            effective_max_tokens=effective_max_tokens,
            effective_temperature=effective_temperature,
            tool_trace=trace,
        )


def echo_plan_turn(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> ModelTurn:
    """Source-copy negative control. Its only inputs are the ordinary prompt and grep results."""
    if messages[-1]["role"] == "user":
        return ModelTurn(
            content="",
            tool_calls=[{"id": "echo", "type": "function", "function": {"name": "grep", "arguments": '{"pattern":"."}'}}],
        )
    files: dict[str, list[str]] = {}
    for line in messages[-1]["content"].splitlines():
        hit = re.match(r"^([^:]+):\d+: (.*)$", line)
        if hit:
            files.setdefault(hit[1], []).append(hit[2].strip())
    declaration = re.compile(r"^(?:pub )?(?:fn .*\{$|type [^ ]+ = \w+$|class |impl )")
    targets = [
        f for f, lines in files.items()
        if not f.startswith("test") and any(declaration.match(line) for line in lines)
    ]
    copied = (
        messages[0]["content"].split("You are operating")[0] + messages[1]["content"]
        + " " + " ".join(f + " " + " ".join(lines) for f, lines in files.items())
    )
    cmd = "cargo test" if "Cargo.toml" in files else "blood test" if "package.blood" in files else "pytest"
    return ModelTurn(
        content=json.dumps({"files_to_modify": targets, "steps": [copied], "verification_cmd": cmd}),
        tool_calls=[],
    )


def _run_plan_tests(
    task: PlanTask,
    files: dict[str, str],
    *,
    hidden: bool,
    blood_cmd: str,
    timeout_s: float,
) -> tuple[bool, str]:
    """Rebuild from catalog files and candidate sources. Never execute a model's verification_cmd."""
    workspace = dict(task.files)
    for name, text in files.items():
        if name not in workspace or not isinstance(text, str):
            return False, f"Unexpected file or invalid content: {name}"
        if name in task.protected_files and text != workspace[name]:
            return False, f"Changed protected file: {name}"
        workspace[name] = text
    if hidden:
        test_file, = (p for p in task.protected_files if p == "tests.blood" or p.startswith("tests/"))
        workspace[test_file] += "\n" + task.hidden_tests

    if task.language == "blood":
        version = preflight(blood_cmd)
        if not check_pinned_blood_version(version):
            return False, f"Expected pinned Blood compiler, got {version.stdout} {version.stderr}"
        base = (*parse_blood_cmd(blood_cmd), "--db", ".blood_store")
        commands = [(*base, "check"), (*base, "test")]
        passed_pattern = r"\bpassed=(\d+)\b"
    elif task.language == "rust":
        commands = [("cargo", "test", "--offline")]
        passed_pattern = r"test result: ok\. (\d+) passed"
    elif task.language == "python":
        # Use the active uv interpreter, ignoring inherited PYTHONPATH and user sites.
        commands = [(sys.executable, "-E", "-s", "-m", "pytest", "--color=no", "-q", "tests")]
        passed_pattern = r"(\d+) passed"
    else:
        raise ValueError(f"Unsupported Plan fixture language: {task.language}")

    with tempfile.TemporaryDirectory(prefix=f"grade_{task.id}_") as tmp:
        OpenCodeWorkspace(Path(tmp), files=workspace)
        for command in commands:
            outcome = run_cmd(command, cwd=Path(tmp), timeout_s=timeout_s)
            output = outcome.stdout + "\n" + outcome.stderr
            if outcome.timed_out:
                return False, f"Timed out running {command!r}"
            if not outcome.ok:
                return False, output.strip()
        # Each fixture has one visible test plus an independent held-back test.
        if max(map(int, re.findall(passed_pattern, output)), default=0) < 1 + int(hidden):
            return False, f"Missing successful test outcomes: {output.strip()}"
    return True, ""


def grade_plan_build(
    task: PlanTask,
    files: dict[str, str],
    *,
    blood_cmd: str = "blood",
    timeout_s: float = 30.0,
) -> tuple[bool, str]:
    """Grade an in-memory replacement patch against fresh visible and held-back tests."""
    return _run_plan_tests(task, files, hidden=True, blood_cmd=blood_cmd, timeout_s=timeout_s)


def verify_plan_task(
    task: PlanTask, *, blood_cmd: str = "blood", timeout_s: float = 30.0,
) -> tuple[bool, float, str]:
    """Check the starter failure, reference patch, no-op submission and reference planner."""
    passed, diag = _run_plan_tests(task, {}, hidden=False, blood_cmd=blood_cmd, timeout_s=timeout_s)
    if passed or not re.search(task.starter_failure, diag):
        return False, 0.0, f"Starter did not reproduce {task.starter_failure!r}: {diag}"
    try:
        patch = dict(task.reference_files)
    except ValueError as exc:
        return False, 0.0, str(exc)
    if set(patch) != set(task.target_files):
        return False, 0.0, "Reference patch must change exactly the intended files"
    passed, diag = grade_plan_build(task, patch, blood_cmd=blood_cmd, timeout_s=timeout_s)
    if not passed:
        return False, 0.0, f"Reference patch failed: {diag}"
    passed, diag = grade_plan_build(task, {}, blood_cmd=blood_cmd, timeout_s=timeout_s)
    if passed:
        return False, 0.0, "No-op submission passed"
    step = 0

    def ref_turn(_msgs: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> ModelTurn:
        nonlocal step
        if step < len(task.required_reads):
            path = task.required_reads[step]
            step += 1
            return ModelTurn(
                content="",
                tool_calls=[
                    {
                        "id": f"ref_read_{step}",
                        "type": "function",
                        "function": {"name": "read", "arguments": json.dumps({"path": path})},
                    }
                ],
            )
        return ModelTurn(
            content="```plan-json\n" + json.dumps(task.reference_plan, indent=2) + "\n```",
            tool_calls=[],
            finish_reason="stop",
        )

    run = evaluate_plan_task(
        task,
        mode=ContextMode.TINY_ANCHOR,
        model="reference-planner",
        turn_fn=ref_turn,
        enable_skill_tool=False,
        max_turns=len(task.required_reads) + 2,
    )
    ok = run.passed and run.plan_score == 1.0 and run.grade.no_mutations
    diag = "" if ok else json.dumps(dataclasses.asdict(run.grade), indent=2)
    return ok, run.plan_score, diag
