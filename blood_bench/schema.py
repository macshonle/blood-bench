"""Core data structures for blood-bench tasks, runs, and compiler verdicts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from .families import task_family_id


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
    hidden_test_harness: str = ""
    # Function, zero-based parameter (None for return), refined and raw types.
    shadow_type_site: tuple[str, int | None, str, str] | None = None
    helper_probe: str = ""
    helper_probe_body: str = ""
    family_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "family_id", task_family_id(self.id))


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
    test_ok: bool | None
    negative_rejects_ok: bool | None
    diagnostic: str
    wall_ms: int
    interface_ok: bool | None = None
    failure_stage: str = ""
    test_failure_kind: str = ""
    criteria: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Keep the statuses in asdict()/JSONL, including observations skipped
        # after a check error. No inference from words in user diagnostics.
        def status(value: bool | None, absent: str = "unrun") -> str:
            return absent if value is None else ("pass" if value else "fail")

        dynamic = self.test_ok
        if self.test_failure_kind == "assertion":
            dynamic = True
        elif self.test_failure_kind in ("timeout", "harness"):
            dynamic = None
        defaults = {
            "interface": status(self.interface_ok, "unmeasured"),
            "static_refinement": status(self.negative_rejects_ok, "inapplicable"),
            "dynamic_safety": status(dynamic),
            "functional_correctness": status(self.test_ok),
        }
        object.__setattr__(self, "criteria", defaults | self.criteria)

    @property
    def passed(self) -> bool:
        return (
            self.check_ok and self.test_ok is True
            and self.failure_stage in ("", "passed")
            and all(outcome not in ("fail", "unrun") for outcome in self.criteria.values())
        )

    def _ok(self, key: str) -> bool | None:
        return {"pass": True, "fail": False}.get(self.criteria[key])

    @property
    def static_refinement_ok(self) -> bool | None:
        return self._ok("static_refinement")

    @property
    def dynamic_safety_ok(self) -> bool | None:
        return self._ok("dynamic_safety")

    @property
    def functional_correctness_ok(self) -> bool | None:
        return self._ok("functional_correctness")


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
    effective_max_tokens: int | None = None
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
