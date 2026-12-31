"""Core data structures for blood-bench tasks, runs, and compiler verdicts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Split(StrEnum):
    TRAIN = "train"
    EVAL = "eval"
    CONFIRM = "confirm"


class TaskFamily(StrEnum):
    SCALAR_REFINEMENT = "scalar_refinement"
    COLLECTION_BOUNDS = "collection_bounds"
    DATA_INVARIANT = "data_invariant"
    EFFECTS_AND_ERRORS = "effects_and_errors"
    MODEL_CHECK = "model_check"
    ALGO_PSEUDOCODE = "algo_pseudocode"
    REFINEMENT_SHADOW = "refinement_shadow"


class ContextMode(StrEnum):
    FULL_SKILL = "full_skill"
    TINY_ANCHOR = "tiny_anchor"
    NO_ANCHOR = "no_anchor"


class HarnessMode(StrEnum):
    DIRECT = "direct"
    OPENCODE = "opencode"


@dataclass(frozen=True)
class Task:
    """One self-contained Blood v0.0.28 coding task with deterministic oracle."""

    id: str
    split: Split
    family: TaskFamily
    title: str
    provenance: str
    prompt: str
    signature_hint: str
    test_harness: str
    reference_solution: str = ""
    negative_compile_cases: tuple[str, ...] = ()
    forbidden_patterns: tuple[tuple[str, str], ...] = ()
    required_signatures: tuple[str, ...] = ()
    shadow_scaffold_refined: str = ""
    shadow_scaffold_unrefined: str = ""
    shadow_fn_name: str = ""
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class CommandOutcome:
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    wall_ms: int
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.returncode == 0


@dataclass(frozen=True)
class GradeResult:
    task_id: str
    check_ok: bool
    test_ok: bool
    negative_rejects_ok: bool
    diagnostic: str
    wall_ms: int
    interface_ok: bool = True
    failure_stage: str = ""

    @property
    def passed(self) -> bool:
        return self.check_ok and self.interface_ok and self.test_ok and self.negative_rejects_ok

    @property
    def static_refinement_ok(self) -> bool:
        """Compiler accepted required refinement obligations without forbidden runtime constructors."""
        return self.check_ok and self.interface_ok and self.negative_rejects_ok and self.failure_stage != "policy"

    @property
    def dynamic_safety_ok(self) -> bool:
        """Compiled and completed tests without runtime traps, panics, or contract violations."""
        if not self.check_ok:
            return False
        if self.test_ok:
            return True
        diag_l = self.diagnostic.lower()
        return not any(tok in diag_l for tok in ("trap", "panic", "contract", "refinement"))

    @property
    def functional_correctness_ok(self) -> bool:
        """Compiled and passed all independent behavioral tests."""
        return self.check_ok and self.test_ok


@dataclass(frozen=True)
class ShadowGradeResult:
    """Paired grading outcome for the exact same body under refined vs. unrefined scaffolds."""

    task_id: str
    refined: GradeResult
    unrefined: GradeResult
    regime: str
    refined_error_kind: str = ""


@dataclass
class AttemptRecord:
    attempt: int
    raw_response: str
    extracted_code: str
    grade: GradeResult
    prompt_tokens_est: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    effective_max_tokens: int = 0
    effective_temperature: float | None = None
    wall_ms: int = 0
    shadow: ShadowGradeResult | None = None


@dataclass
class ToolCallRecord:
    turn: int
    tool: str
    ok: bool
    wall_ms: int = 0
    summary: str = ""


@dataclass
class TaskRun:
    task_id: str
    split: str
    family: str
    context_mode: str
    model: str
    passed: bool
    attempts: list[AttemptRecord] = field(default_factory=list)
    harness: str = HarnessMode.DIRECT.value
    tool_turns: int = 0
    edit_calls: int = 0
    edit_successes: int = 0
    edit_success_rate: float | None = None
    skill_loaded: bool = False
    tool_trace: list[ToolCallRecord] = field(default_factory=list)
