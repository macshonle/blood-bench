"""Cross-platform Blood compiler runner and OpenAI-compatible evaluation harness."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dataclasses import dataclass, replace

from .catalog import TINY_ANCHOR, check_records_eval_overlap, check_train_eval_overlap, get_tasks
from .schema import (
    AttemptRecord,
    CommandOutcome,
    ContextMode,
    GradeResult,
    ShadowGradeResult,
    Split,
    Task,
    TaskRun,
)

CODE_BLOCK_RE = re.compile(r"```(?:blood)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
PINNED_BLOOD_VERSION = "0.0.28"
PINNED_BLOOD_BUILD = "43475fb3"


@dataclass(frozen=True)
class DirectCompletion:
    """Rich direct completion response preserving usage, finish_reason, and effective decoding params."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    effective_max_tokens: int = 0
    effective_temperature: float | None = None


def parse_blood_cmd(blood_cmd: str = "blood") -> tuple[str, ...]:
    """Split a Blood invocation such as 'blood' or 'wsl blood' safely."""
    parts = tuple(shlex.split(blood_cmd))
    if not parts:
        raise ValueError("blood_cmd must not be empty")
    return parts


def run_cmd(
    argv: tuple[str, ...],
    *,
    cwd: Path | None = None,
    timeout_s: float = 30.0,
) -> CommandOutcome:
    """Execute a subprocess with deterministic timeout handling."""
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        wall_ms = int((time.perf_counter() - start) * 1000)
        return CommandOutcome(
            command=argv,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            wall_ms=wall_ms,
        )
    except FileNotFoundError as exc:
        wall_ms = int((time.perf_counter() - start) * 1000)
        return CommandOutcome(
            command=argv,
            returncode=127,
            stdout="",
            stderr=str(exc),
            wall_ms=wall_ms,
        )
    except subprocess.TimeoutExpired as exc:
        wall_ms = int((time.perf_counter() - start) * 1000)
        return CommandOutcome(
            command=argv,
            returncode=-1,
            stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
            wall_ms=wall_ms,
            timed_out=True,
        )


def preflight(blood_cmd: str = "blood") -> CommandOutcome:
    """Verify that the pinned Blood toolchain is reachable (native or via WSL2)."""
    base = parse_blood_cmd(blood_cmd)
    return run_cmd((*base, "--version"), timeout_s=15.0)


def check_pinned_blood_version(outcome: CommandOutcome, expected: str = PINNED_BLOOD_VERSION) -> bool:
    """Return True iff preflight succeeded and mentions the pinned Blood version."""
    if not outcome.ok:
        return False
    banner = (outcome.stdout + " " + outcome.stderr).strip()
    return bool(re.search(rf"\bblood {re.escape(expected)} \(#{PINNED_BLOOD_BUILD}(?:,|\))", banner))


def extract_blood_code(response_text: str) -> str:
    """Extract the first fenced Blood code block, or return trimmed text as fallback."""
    match = CODE_BLOCK_RE.search(response_text)
    if match:
        return match.group(1).strip()
    return response_text.strip()


def distractor_prefix(tokens: int) -> str:
    """Synthetic repository context, independent of task, model and local files.

    The header and each three-digit manifest entry cost 16 Dory tokens.
    Round to whole lines so a longer trial extends the same archive.
    Endpoint prompt usage is authoritative for other tokenizers.
    """
    if tokens < 0:
        raise ValueError("distractor tokens must be nonnegative")
    if tokens == 0:
        return ""
    if tokens < 9:
        return "Repository archive\n\n"
    lines = ["# Repository snapshot\nArchived project documentation index with team names and publication status."]
    teams = ("red", "blue", "green", "gold", "silver")
    statuses = ("draft", "reviewed", "pending", "published")
    for i in range(1, (tokens + 8) // 16):
        lines.append(f"docs/archive/notes-{i:03d}.md | team {teams[i % len(teams)]} | status {statuses[i % len(statuses)]}")
    return "\n".join(lines) + "\n\n"


def build_messages(
    task: Task,
    mode: ContextMode,
    *,
    skill_text: str | None = None,
    prior_code: str | None = None,
    prior_diagnostic: str | None = None,
    distractor_tokens: int = 0,
) -> list[dict[str, str]]:
    """Build chat messages for full_skill, tiny_anchor, or no_anchor arms."""
    if mode is ContextMode.FULL_SKILL:
        if not skill_text or not skill_text.strip():
            raise ValueError("ContextMode.FULL_SKILL requires non-empty skill_text")
        system = (
            "You are writing valid, self-contained Blood code. Follow the Blood "
            "language skill below carefully and reply with a single ```blood code block.\n\n"
            + skill_text.strip()
        )
    elif mode is ContextMode.TINY_ANCHOR:
        system = TINY_ANCHOR
    else:
        system = "Write valid, self-contained Blood code in a single ```blood code block."

    user_parts = [
        f"Task: {task.title}",
        task.prompt,
        "Required public interface:\n```blood\n" + task.signature_hint + "\n```",
    ]
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": distractor_prefix(distractor_tokens) + "\n\n".join(user_parts)},
    ]
    if prior_code is not None and prior_diagnostic is not None:
        messages.append({"role": "assistant", "content": f"```blood\n{prior_code}\n```"})
        messages.append(
            {
                "role": "user",
                "content": (
                    "The Blood compiler/test runner reported the following diagnostic. "
                    "Fix the code and return a single ```blood code block:\n\n"
                    + prior_diagnostic.strip()
                ),
            }
        )
    return messages


PACKAGE_MANIFEST = 'Package { name: "bench_task" }\n'


def _prepare_package(pkg_dir: Path, source: str) -> None:
    """Create a minimal standalone Blood package directory."""
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "package.blood").write_text(PACKAGE_MANIFEST, encoding="utf-8")
    (pkg_dir / "main.blood").write_text(source, encoding="utf-8")


def _strip_line_comments(code: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in code.splitlines())


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_sig(sig: str) -> str:
    """Normalize whitespace, strip `bench_task.` prefix, and ignore parameter names while keeping `mut`/types."""
    s = _normalize_ws(re.sub(r"\bbench_task\.", "", sig))

    def _strip_param_names(m: re.Match[str]) -> str:
        inner = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\s*:", ":", m.group(1))
        return f"({inner})"

    return re.sub(r"\(([^()]*)\)", _strip_param_names, s)


def _sig_matches(required: str, declared_lines: list[str]) -> bool:
    norm_req = _normalize_sig(required)
    for line in declared_lines:
        if line == norm_req:
            return True
        if not required.startswith("pub fn ") and line.startswith(norm_req) and len(line) > len(norm_req):
            nxt = line[len(norm_req)]
            if nxt in (" ", "=", "(", "<", "{", ":"):
                return True
    return False


def _consumer_source(signatures: tuple[str, ...]) -> str:
    """Compile a forwarding call from another namespace for each catalog function.

    The catalog uses simple positional parameters, including mut/move, and
    optional needs/fails clauses. Fail closed if that grammar is extended.
    """
    names = {
        sig.split()[2] for sig in signatures
        if sig.startswith(("pub enum ", "pub struct ", "pub type ", "pub service "))
    }
    lines = ["namespace bench_consumer"]
    for sig in signatures:
        if not sig.startswith("pub fn "):
            continue
        qualified = re.sub(
            r"\b\w+\b", lambda m: "bench_task." + m[0] if m[0] in names else m[0], sig
        )
        match = re.fullmatch(r"pub fn (\w+)\(([^()]*)\)(.*)", qualified)
        if not match:
            raise ValueError(f"Unsupported contract signature {sig!r}")
        name, params, tail = match.groups()
        args = ", ".join(p.split(":", 1)[0].strip() for p in params.split(","))
        propagate = "?" if " fails " in tail else ""
        lines.append(f"priv fn consume_{name}({params}){tail} {{ bench_task.{name}({args}){propagate} }}")
    return "\n".join(lines) + "\n"


def _verify_public_interface(
    base: tuple[str, ...],
    pkg_dir: Path,
    required_signatures: tuple[str, ...],
    timeout_s: float,
) -> tuple[bool | None, str]:
    """Check exact function contracts and compile qualified calls outside bench_task."""
    if not required_signatures:
        return None, ""
    sig_res = run_cmd(
        (*base, "--db", ".blood_store", "map", "--sig", "bench_task.*"),
        cwd=pkg_dir,
        timeout_s=timeout_s,
    )
    if not sig_res.ok:
        return False, f"Interface inspection failed: {(sig_res.stderr or sig_res.stdout).strip()}"
    declared_lines = [
        _normalize_sig(ln)
        for ln in sig_res.stdout.splitlines()
        if "bench_task." in ln
    ]
    missing = [req for req in required_signatures if not _sig_matches(req, declared_lines)]
    if missing:
        return False, "Interface mismatch in bench_task.*; missing required public declarations: " + "; ".join(missing)
    (pkg_dir / "consumer.blood").write_text(_consumer_source(required_signatures), encoding="utf-8")
    consumer = run_cmd((*base, "--db", ".blood_store", "check"), cwd=pkg_dir, timeout_s=timeout_s)
    if not consumer.ok:
        return False, "Public consumer failed: " + (consumer.stderr or consumer.stdout).strip()
    return True, ""


def _negative_probes(
    task: Task, code: str, root: Path, base: tuple[str, ...], timeout_s: float
) -> tuple[bool | None, str]:
    if not task.negative_compile_cases:
        return None, ""
    errors = []
    for idx, snippet in enumerate(task.negative_compile_cases):
        pkg = root / f"pkg_neg_{idx}"
        _prepare_package(pkg, code.rstrip() + "\n\n" + snippet + "\n")
        result = run_cmd((*base, "--db", ".blood_store", "check"), cwd=pkg, timeout_s=timeout_s)
        diag = (result.stderr + "\n" + result.stdout).strip()
        if result.ok:
            errors.append(f"Refinement failure: invalid case {idx} unexpectedly passed blood check.")
        elif result.timed_out or not re.search(r"(?m)^\[check\] rejected contract_violation_static:", diag):
            errors.append(f"Probe {idx} lacked a static contract violation (timeout={result.timed_out}): {diag[:300]}")
    return not errors, "\n".join(errors)


def _test_outcome(result: CommandOutcome) -> tuple[bool | None, str, str]:
    """Interpret the pinned compiler's structured test observations, never user text."""
    if result.timed_out:
        return None, "timeout", "Blood test timed out"
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        report = {}
    if not isinstance(report, dict) or not report.get("executed") or report.get("refused") or report.get("skipped"):
        return None, "harness", (result.stderr or result.stdout or "No tests executed").strip()
    if result.ok and report.get("ok") and report.get("passed") == report["executed"]:
        return True, "", ""
    failures = [
        choice["observation"] for choice in report.get("choices", [])
        if choice.get("observation") and choice["observation"]["stop"] != "Complete"
    ]
    details = [obs.get("detail", "").strip() for obs in failures]
    diag = "\n".join(details) or "Blood test failed without an observation"
    if any(obs["stop"] in ("Timeout", "TimedOut") or obs.get("budget_reached") for obs in failures):
        return None, "timeout", diag
    if any(detail.startswith(("blood trap:", "blood panic:")) for detail in details):
        return False, "trap", diag
    if details and all(detail.startswith("blood failure:") for detail in details):
        return False, "assertion", diag
    return None, "harness", diag


def grade_solution(
    task: Task,
    code: str,
    *,
    blood_cmd: str = "blood",
    timeout_s: float = 30.0,
) -> GradeResult:
    """Grade public visibility, static rejections and behavior independently."""
    base = parse_blood_cmd(blood_cmd)
    start = time.perf_counter()
    check_ok = False
    interface_ok = negative_ok = test_ok = None
    test_kind = ""

    def finish(stage: str, diagnostic: str) -> GradeResult:
        statuses = {}
        if task.required_signatures and interface_ok is None:
            statuses["interface"] = "unrun"
        if task.negative_compile_cases and negative_ok is None:
            statuses["static_refinement"] = "unrun"
        return GradeResult(
            task.id, check_ok, test_ok, negative_ok, diagnostic,
            int((time.perf_counter() - start) * 1000), interface_ok=interface_ok,
            failure_stage=stage, test_failure_kind=test_kind, criteria=statuses,
        )

    for pattern, reason in task.forbidden_patterns:
        if re.search(pattern, _strip_line_comments(code)):
            return finish("policy", f"Policy violation: {reason}")
    with tempfile.TemporaryDirectory(prefix=f"blood_bench_{task.id}_") as tmp:
        root = Path(tmp)
        main_pkg = root / "pkg_main"
        _prepare_package(main_pkg, code)
        tests = "namespace bench_task\n\n" + task.test_harness + "\n" + task.hidden_test_harness
        (main_pkg / "tests.blood").write_text(tests, encoding="utf-8")
        checked = run_cmd((*base, "--db", ".blood_store", "check"), cwd=main_pkg, timeout_s=timeout_s)
        if not checked.ok:
            diag = "Blood check timed out" if checked.timed_out else (checked.stderr or checked.stdout).strip()
            return finish("check", diag)
        check_ok = True
        negative_ok, neg_diag = _negative_probes(task, code, root, base, timeout_s)
        interface_ok, iface_diag = _verify_public_interface(base, main_pkg, task.required_signatures, timeout_s)
        if interface_ok is False:
            return finish("interface", iface_diag)
        tested = run_cmd((*base, "--db", ".blood_store", "--json", "test"), cwd=main_pkg, timeout_s=timeout_s)
        test_ok, test_kind, diag = _test_outcome(tested)
        if not test_ok:
            return finish("test", diag)
        if task.helper_probe:
            # An independent intervention tests use of the returned value,
            # including dead calls that would fool a search for the name.
            name = task.shadow_type_site[0]
            bounds = _function_body_bounds(code, name)
            if not bounds:
                return finish("helper", f"Missing unique helper {name}")
            probe_pkg = root / "pkg_helper"
            altered = code[:bounds[0]] + task.helper_probe_body + code[bounds[1]:]
            _prepare_package(probe_pkg, altered)
            (probe_pkg / "tests.blood").write_text("namespace bench_task\n" + task.helper_probe, encoding="utf-8")
            probe = run_cmd((*base, "--db", ".blood_store", "--json", "test"), cwd=probe_pkg, timeout_s=timeout_s)
            probe_ok, _, _ = _test_outcome(probe)
            if probe_ok is not True:
                return finish("helper", f"Could not verify the result from {name} is used.")
        if negative_ok is False:
            return finish("negative_probe", neg_diag)
        return finish("passed", "")


def _mask_literals(code: str) -> str:
    """Mask comments and string literals while preserving all source offsets."""
    return re.sub(r'//[^\n]*|r(?P<hashes>#+)".*?"(?P=hashes)|"(?:\\.|[^"\\])*"',
                  lambda m: " " * len(m[0]), code, flags=re.DOTALL)


def _function_body_bounds(code: str, fn_name: str) -> tuple[int, int] | None:
    masked = _mask_literals(code)
    pattern = rf"\bfn\s+{re.escape(fn_name)}\s*\([^)]*\)[^{{;]*\{{"
    matches = list(re.finditer(pattern, masked))
    if len(matches) != 1:
        return None
    start = matches[0].end()
    depth = 1
    for idx in range(start, len(masked)):
        if masked[idx] == "{":
            depth += 1
        elif masked[idx] == "}":
            depth -= 1
            if not depth:
                return start, idx
    return None


def extract_function_body(code: str, fn_name: str) -> str | None:
    """Extract a simple Blood function body for diagnostics, never for live grading."""
    bounds = _function_body_bounds(code, fn_name)
    return code[slice(*bounds)].strip() if bounds else None


def _unrefine(code: str, site: tuple[str, int | None, str, str]) -> str | None:
    """Rewrite exactly one scalar annotation in a catalog shadow signature."""
    name, param, refined, raw = site
    masked = _mask_literals(code)
    decl = rf"\bfn\s+{re.escape(name)}\s*\((?P<args>[^()]*)\)\s*->\s*(?P<ret>[\w.]+)"
    matches = list(re.finditer(decl, masked))
    if len(matches) != 1:
        return None
    match = matches[0]
    if param is None:
        start, end = match.span("ret")
    else:
        args = list(re.finditer(r":\s*([\w.]+)", match["args"]))
        if param >= len(args):
            return None
        start, end = args[param].span(1)
        start += match.start("args")
        end += match.start("args")
    if masked[start:end] not in (refined, "bench_task." + refined):
        return None
    return code[:start] + raw + code[end:]


def _classify_refined_error(diag: str) -> str:
    if "contract_violation_static" in diag:
        return "contract_violation_static"
    if "type_mismatch" in diag:
        return "type_mismatch"
    return "other" if diag.strip() else ""


def grade_shadow_pair(
    task: Task,
    body: str | None = None,
    *,
    code: str | None = None,
    blood_cmd: str = "blood",
    timeout_s: float = 30.0,
) -> ShadowGradeResult:
    """Compare the submitted program with one annotation removed.

    The body-only API is for canonical verify-shadow fixtures. Live calls pass
    the entire submission to preserve names, auxiliary functions and bindings.
    """
    site = task.shadow_type_site
    if not site:
        raise ValueError(f"Task {task.id} has no shadow type site")
    if (body is None) == (code is None):
        raise ValueError("Pass either fixture body or submitted code")
    if code is None:
        code = task.shadow_scaffold_refined.replace("{{BODY}}", body)
    unrefined = _unrefine(code, site)
    if unrefined is None:
        unrun = GradeResult(
            task.id, False, None, None, "No unique refined type annotation", 0,
            failure_stage="shadow", criteria={"static_refinement": "unrun", "interface": "unrun"},
        )
        return ShadowGradeResult(task.id, unrun, unrun, "unpaired_submission")

    # Keep runtime constructors visible to both shadows. Only the main grade
    # applies a static-only policy. All unaffected API checks remain active.
    ref_task = replace(task, forbidden_patterns=())
    raw_task = replace(
        ref_task,
        required_signatures=tuple(_unrefine(sig, site) or sig for sig in task.required_signatures),
        negative_compile_cases=(),
    )
    ref = grade_solution(ref_task, code, blood_cmd=blood_cmd, timeout_s=timeout_s)
    raw = grade_solution(raw_task, unrefined, blood_cmd=blood_cmd, timeout_s=timeout_s)
    err_kind = _classify_refined_error(ref.diagnostic) if not ref.check_ok else ""
    if "helper" in (ref.failure_stage, raw.failure_stage):
        regime = "helper_not_exercised"
    elif ref.passed and raw.passed:
        regime = "both_pass"
    elif err_kind in ("type_mismatch", "contract_violation_static") and raw.test_ok is False:
        regime = "compiler_caught_bug"
    elif not ref.check_ok and raw.passed:
        regime = "refined_rejected_unrefined_tests_passed"
    elif ref.test_ok is False and raw.test_ok is False:
        regime = "runtime_trap_both" if ref.test_failure_kind == raw.test_failure_kind == "trap" else "compiler_missed_bug"
    elif not ref.check_ok and not raw.check_ok:
        regime = "both_compile_fail"
    else:
        regime = "other"
    return ShadowGradeResult(task.id, ref, raw, regime, err_kind)


def chat_complete_rich(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str = "",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    seed: int = 421,
    timeout_s: float = 120.0,
) -> DirectCompletion:
    """OpenAI-compatible /v1/chat/completions client returning content + actual usage & effective params."""
    url = base_url.rstrip("/") + "/chat/completions"
    is_reasoning = model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
    if is_reasoning:
        eff_max_tokens = max(max_tokens, 4096)
        eff_temp: float | None = None
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": eff_max_tokens,
            "seed": seed,
        }
    else:
        eff_max_tokens = max_tokens
        eff_temp = temperature
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    return DirectCompletion(
        content=choice["message"].get("content") or "",
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        finish_reason=str(choice.get("finish_reason") or ""),
        effective_max_tokens=eff_max_tokens,
        effective_temperature=eff_temp,
    )


def chat_complete(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str = "",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    seed: int = 421,
    timeout_s: float = 120.0,
) -> str:
    """Backwards-compatible text-only wrapper over `chat_complete_rich`."""
    return chat_complete_rich(
        base_url=base_url,
        model=model,
        messages=messages,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        timeout_s=timeout_s,
    ).content


def _estimate_tokens(messages: list[dict[str, str]]) -> int:
    return sum(max(1, len(m.get("content", "")) // 4) for m in messages)


def evaluate_task(
    task: Task,
    *,
    mode: ContextMode,
    model: str,
    complete_fn: Callable[[list[dict[str, str]]], str | DirectCompletion],
    skill_text: str | None = None,
    max_repairs: int = 2,
    distractor_tokens: int = 0,
    blood_cmd: str = "blood",
    timeout_s: float = 30.0,
    grade_fn: Callable[[Task, str], GradeResult] | None = None,
) -> TaskRun:
    """Run pass@1 + up to max_repairs compiler-guided repair attempts on one task."""
    grader = grade_fn or (lambda t, c: grade_solution(t, c, blood_cmd=blood_cmd, timeout_s=timeout_s))
    attempts: list[AttemptRecord] = []
    prior_code: str | None = None
    prior_diag: str | None = None
    passed = False

    for attempt_idx in range(1, max_repairs + 2):
        messages = build_messages(
            task,
            mode,
            skill_text=skill_text,
            prior_code=prior_code,
            prior_diagnostic=prior_diag,
            distractor_tokens=distractor_tokens,
        )
        t0 = time.perf_counter()
        resp = complete_fn(messages)
        model_ms = int((time.perf_counter() - t0) * 1000)
        if isinstance(resp, DirectCompletion):
            raw = resp.content
            p_toks = resp.prompt_tokens
            c_toks = resp.completion_tokens
            f_reason = resp.finish_reason
            eff_max = resp.effective_max_tokens
            eff_temp = resp.effective_temperature
        else:
            raw = resp
            p_toks = 0
            c_toks = 0
            f_reason = ""
            eff_max = None
            eff_temp = None
        code = extract_blood_code(raw)
        grade = grader(task, code)
        shadow_res: ShadowGradeResult | None = None
        if (
            grade_fn is None
            and task.shadow_scaffold_refined
            and task.shadow_scaffold_unrefined
            and task.shadow_fn_name
        ):
            shadow_res = grade_shadow_pair(task, code=code, blood_cmd=blood_cmd, timeout_s=timeout_s)
        attempts.append(
            AttemptRecord(
                attempt=attempt_idx,
                raw_response=raw,
                extracted_code=code,
                grade=grade,
                prompt_tokens_est=_estimate_tokens(messages),
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                finish_reason=f_reason,
                effective_max_tokens=eff_max,
                effective_temperature=eff_temp,
                wall_ms=model_ms,
                shadow=shadow_res,
            )
        )
        if grade.passed:
            passed = True
            break
        prior_code = code
        prior_diag = grade.diagnostic or "Compilation or test failed without stderr."

    return TaskRun(
        task_id=task.id,
        split=task.split.value,
        family=task.family.value,
        context_mode=mode.value,
        model=model,
        passed=passed,
        attempts=attempts,
    )


# Targeted anti-Rust -> Blood v0.0.28 repair pairs verified by `blood-bench verify-repairs`
# (every broken snippet must fail `blood check` and every fixed snippet must pass).
ANTI_RUST_REPAIRS: tuple[tuple[str, str, str, str], ...] = (
    (
        "repair-let-mut-and-usize",
        "Fix `let mut` and `usize` for Blood v0.0.28.",
        "namespace fix_demo\npub fn count_pos(xs: [i64]) -> usize {\n    let mut n: usize = 0\n    for x in xs { if x > 0 { n += 1 } }\n    n\n}",
        "namespace fix_demo\npub fn count_pos(xs: [i64]) -> u64 {\n    let n: u64 = 0\n    for x in xs { if x > 0 { n += 1 } }\n    n\n}",
    ),
    (
        "repair-as-cast-and-block-comment",
        "Fix `as` cast and `/* */` block comment for Blood v0.0.28.",
        "namespace fix_demo\n/* convert non-negative i64 */\npub fn to_count(x: i64) -> u64 {\n    if x <= 0 { 0 } else { x as u64 }\n}",
        "namespace fix_demo\n// convert non-negative i64\npub fn to_count(x: i64) -> u64 {\n    if x <= 0 { 0 } else { x.to_u64() }\n}",
    ),
    (
        "repair-option-syntax",
        "Fix `Option::Some` / `Option::None` / `unwrap_or` to Blood v0.0.28 `.Some` / `.None` / `??`.",
        "namespace fix_demo\npub fn first_or(xs: [i64], fb: i64) -> i64 {\n    let v: Option<i64> = if xs.len() > 0 { Option::Some(xs[0]) } else { Option::None }\n    v.unwrap_or(fb)\n}",
        "namespace fix_demo\npub fn first_or(xs: [i64], fb: i64) -> i64 {\n    let v: Option<i64> = if xs.len() > 0 { .Some(xs[0]) } else { .None }\n    v ?? fb\n}",
    ),
    (
        "repair-mut-callsite",
        "Fix missing call-site `mut` annotation on mutable argument in Blood v0.0.28.",
        "namespace fix_demo\npub fn bump(mut n: u64) { n += 1 }\npub fn bump_twice(mut n: u64) {\n    bump(n)\n    bump(n)\n}",
        "namespace fix_demo\npub fn bump(mut n: u64) { n += 1 }\npub fn bump_twice(mut n: u64) {\n    bump(mut n)\n    bump(mut n)\n}",
    ),
    (
        "repair-needs-fails-order",
        "Fix `needs`/`fails` placement to come after `-> R` in Blood v0.0.28.",
        "namespace fix_demo\npub service IdGen { fn next_id() -> u64; }\n@derive(Copy, std.Eq)\npub enum IdErr { Overflow }\npub fn alloc_id(limit: u64) needs { IdGen } fails { IdErr } -> u64 {\n    let id = IdGen.next_id()\n    if id >= limit { fail IdErr.Overflow }\n    id\n}",
        "namespace fix_demo\npub service IdGen { fn next_id() -> u64; }\n@derive(Copy, std.Eq)\npub enum IdErr { Overflow }\npub fn alloc_id(limit: u64) -> u64 needs { IdGen } fails { IdErr } {\n    let id = IdGen.next_id()\n    if id >= limit { fail IdErr.Overflow }\n    id\n}",
    ),
    (
        "repair-double-colon-path",
        "Fix Rust `::` associated-function separator to Blood v0.0.28 `.` (`Vec.new`, `Box.new`, `Map.new`).",
        "namespace fix_demo\npub struct Node { val: i64, next: Option<Box<Node>> }\npub fn single_node(v: i64) -> Vec<Box<Node>> {\n    let out = Vec::new<Box<Node>>()\n    out.push(Box::new(Node { val: v, next: .None }))\n    out\n}",
        "namespace fix_demo\npub struct Node { val: i64, next: Option<Box<Node>> }\npub fn single_node(v: i64) -> Vec<Box<Node>> {\n    let out = Vec.new<Box<Node>>()\n    out.push(Box.new(Node { val: v, next: .None }))\n    out\n}",
    ),
    (
        "repair-range-pattern-match",
        "Fix unsupported Rust `0..=3` match range patterns to `if`/`else if` guards in Blood v0.0.28.",
        "namespace fix_demo\npub type Score = u8 where self <= 10\npub fn tier(s: Score) -> str {\n    match s {\n        0..=3 => \"low\",\n        4..=7 => \"mid\",\n        _ => \"high\",\n    }\n}",
        "namespace fix_demo\npub type Score = u8 where self <= 10\npub fn tier(s: Score) -> str {\n    if s <= 3 { \"low\" }\n    else if s <= 7 { \"mid\" }\n    else { \"high\" }\n}",
    ),
)


def verify_anti_rust_repairs(blood_cmd: str = "blood", timeout_s: float = 30.0) -> list[tuple[str, bool, bool, str]]:
    """Verify each repair pair's broken code fails `blood check` and fixed code passes."""
    base = parse_blood_cmd(blood_cmd)
    results: list[tuple[str, bool, bool, str]] = []
    for rid, _, broken, fixed in ANTI_RUST_REPAIRS:
        with tempfile.TemporaryDirectory(prefix=f"blood_rep_{rid}_") as tmp:
            root = Path(tmp)
            b_dir = root / "broken"
            f_dir = root / "fixed"
            _prepare_package(b_dir, broken.rstrip() + "\n")
            _prepare_package(f_dir, fixed.rstrip() + "\n")
            b_res = run_cmd((*base, "--db", ".blood_store", "check"), cwd=b_dir, timeout_s=timeout_s)
            f_res = run_cmd((*base, "--db", ".blood_store", "check"), cwd=f_dir, timeout_s=timeout_s)
            diag = "" if (not b_res.ok and f_res.ok) else (
                f"broken_ok={b_res.ok} fixed_ok={f_res.ok} "
                + (f_res.stderr or f_res.stdout).strip()[:200]
            )
            results.append((rid, not b_res.ok, f_res.ok, diag))
    return results


_TOPLEVEL_DECL_RE = re.compile(
    r"^(?:(?:pub|priv)\s+)?(?:fn|struct|enum|type|service|effect|const|test|layer|verify)\b"
)
_SKIP_SOURCE_DIRS = frozenset({".git", ".blood_store", ".opencode", "target", "__pycache__", "node_modules"})


def _chunk_blood_source(code: str, *, max_chunk_chars: int = 3200) -> list[str]:
    """Split only between declarations. Never cut a declaration to meet a character budget."""
    text = code.strip()
    if not text:
        return []
    if max_chunk_chars <= 0 or len(text) <= max_chunk_chars:
        return [text]

    lines = text.splitlines()
    starts: list[int] = []
    pending: int | None = None
    for i, line in enumerate(lines):
        if line.startswith(("///", "@")) and pending is None:
            pending = i
        if _TOPLEVEL_DECL_RE.match(line):
            starts.append(i if pending is None else pending)
            pending = None
    if not starts:
        return [text]

    header = "\n".join(lines[: starts[0]]).strip()
    prefix = header + "\n\n" if header else ""
    chunks: list[str] = []
    block = ""
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        declaration = "\n".join(lines[start:end]).strip()
        candidate = f"{block}\n\n{declaration}" if block else declaration
        if block and len(prefix + candidate) > max_chunk_chars:
            chunks.append(prefix + block)
            block = declaration
        else:
            block = candidate
    chunks.append(prefix + block)
    return chunks


def _extract_first_fn_span(code: str) -> tuple[str, str, str] | None:
    """Find a complete module-level function, skipping braced effect rows."""
    # Keep byte offsets stable while ignoring braces in strings and comments.
    masked = re.sub(r'"(?:\\.|[^"\\])*"|//[^\n]*', lambda m: " " * len(m[0]), code)
    pattern = re.compile(r"^(?:(?:pub|priv)\s+)?fn\s+([\w.]+)\s*(?:<[^>\n]*>)?\(", re.M)
    for match in pattern.finditer(masked):
        fn_name = match[1]
        depth = 0
        body = None
        for brace in re.finditer(r"[{}]", masked[match.end() :]):
            i = match.end() + brace.start()
            if brace[0] == "{":
                if depth == 0 and not re.search(r"\b(?:needs|fails)\s*$", masked[match.start() : i]):
                    body = i
                depth += 1
            else:
                depth -= 1
                if depth == 0 and body is not None:
                    if len(code[body + 1 : i].strip()) >= 12:
                        header = code[match.start() : body + 1]
                        return fn_name, code[match.start() : i + 1], f"{header}\n    // TODO: implement {fn_name}\n}}"
                    break
    return None


def _format_tool_call_xml(name: str, args: dict[str, object]) -> str:
    """Format a tool call in Dory/OpenCode XML style for training targets/history."""
    lines = [f"<tool_call>\n<function={name}>"]
    for k, v in args.items():
        val_s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        lines.append(f"<parameter={k}>\n{val_s}\n</parameter>")
    lines.append("</function>\n</tool_call>")
    return "\n".join(lines)


def _corpus_manifest(source_file: str) -> str:
    ffi = ", ffi: Ffi {}" if source_file in {"byte_keys.blood", "filter.blood"} else ""
    return 'Package { name: "corpus_item"' + ffi + " }\n"


def _distill_edit(
    row: dict, draft: str, old: str, new: str, request: str, full_context: str,
) -> dict:
    """Use the same structured read history, Build tool definitions and edit schema as serving."""
    from .catalog import TINY_ANCHOR_OPENCODE
    from .opencode import OPENCODE_TOOLS, OpenCodeWorkspace

    read_args = {"path": "main.blood"}
    with tempfile.TemporaryDirectory() as tmp:
        ws = OpenCodeWorkspace(Path(tmp), files={"main.blood": draft.rstrip() + "\n"})
        ok, lines = ws.dispatch("read", read_args)
        if not ok:
            raise RuntimeError(f"Cannot read {row['id']}: {lines}")
    history = [
        {"role": "user", "content": request},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "read_1", "type": "function", "function": {"name": "read", "arguments": json.dumps(read_args)}}
        ]},
        {"role": "tool", "name": "read", "tool_call_id": "read_1", "content": lines},
    ]
    instruction = "Edit main.blood in the Blood v0.0.28 workspace. Emit one exact `edit` tool call."
    return {
        **row,
        "id": "opencode-" + row["id"],
        "kind": "opencode_source_edit" if row["kind"] == "source_chunk" else "opencode_compiler_repair",
        "mask_prior_assistant_turns": True,
        "teacher_messages": [{"role": "system", "content": instruction + "\n\n" + full_context}, *history],
        "student_messages": [{"role": "system", "content": TINY_ANCHOR_OPENCODE + "\n\n" + instruction}, *history],
        "tools": OPENCODE_TOOLS,
        "target_completion": _format_tool_call_xml(
            "edit", {"path": "main.blood", "oldString": old, "newString": new}
        ),
    }


def _check_distill_row(row: dict, compiler: tuple[str, ...]) -> None:
    """Check the exact serialized code or replay the serialized read → edit before checking."""
    from .dory_server import parse_dory_tool_calls
    from .opencode import OPENCODE_TOOLS, OpenCodeWorkspace

    target = row["target_completion"]
    with tempfile.TemporaryDirectory(prefix="blood_export_") as tmp:
        root = Path(tmp)
        (root / "package.blood").write_text(row["manifest"], encoding="utf-8")
        if row["kind"].startswith("opencode_"):
            text, calls, thinking = parse_dory_tool_calls(target, OPENCODE_TOOLS)
            if text or thinking or len(calls) != 1 or calls[0]["function"]["name"] != "edit":
                raise ValueError(f"Invalid edit target for {row['id']}")
            arguments = json.loads(calls[0]["function"]["arguments"])
            if set(arguments) != {"path", "oldString", "newString"} or arguments["path"] != "main.blood":
                raise ValueError(f"Invalid edit arguments for {row['id']}")
            read_output = row["student_messages"][-1]["content"]
            draft = re.sub(r"^\d+: ", "", read_output, flags=re.M)
            ws = OpenCodeWorkspace(root, files={"main.blood": draft + "\n"})
            if ws.dispatch("read", {"path": "main.blood"}) != (True, read_output):
                raise ValueError(f"Incomplete read for {row['id']}")
            ok, detail = ws.dispatch("edit", arguments)
            if not ok:
                raise ValueError(f"Cannot replay {row['id']}: {detail}")
            source = ws.read_main_code()
        else:
            source = extract_blood_code(target) + "\n"
            (root / "main.blood").write_text(source, encoding="utf-8")
        if hashlib.sha256(source.encode()).hexdigest() != row["fixed_sha256"]:
            raise ValueError(f"Unexpected reconstructed source for {row['id']}")
        result = run_cmd((*compiler, "--db", ".blood_store", "check"), cwd=root)
        if not result.ok:
            detail = (result.stderr or result.stdout).strip()[:500]
            raise RuntimeError(f"Rejected export {row['id']}: {detail}")


def _distill_text(value: object) -> str:
    """Extract message text and tool fields without escaped JSON line breaks."""
    if isinstance(value, dict):
        return "\n".join(_distill_text(v) for v in value.values())
    if isinstance(value, list):
        return "\n".join(_distill_text(v) for v in value)
    return str(value)


def _require_clean(records: list[tuple[str, str]]) -> None:
    hits = check_records_eval_overlap(records, ngram=12)
    if hits:
        raise RuntimeError(f"Refusing to export distill pack with held-out overlap: {hits[:3]}")


def _distill_compiler(blood_cmd: str) -> tuple[str, ...]:
    outcome = preflight(blood_cmd)
    if not check_pinned_blood_version(outcome):
        raise RuntimeError(f"Distill export requires Blood v0.0.28 (#43475fb3): {outcome.stdout or outcome.stderr}")
    return parse_blood_cmd(blood_cmd)


def _mutation_repair(
    source_row: dict, mutation: tuple[str, str], compiler: tuple[str, ...], full_context: str,
) -> tuple[dict, dict]:
    """Generate direct and surgical versions of a real rejected compiler repair."""
    fixed = extract_blood_code(source_row["target_completion"])
    old, new = mutation
    if fixed.count(old) != 1 or old == new:
        raise ValueError(f"Mutation must select one unique span in {source_row['id']}")
    draft = fixed.replace(old, new)
    with tempfile.TemporaryDirectory(prefix="blood_mutation_") as tmp:
        root = Path(tmp)
        _prepare_package(root, draft + "\n")
        (root / "package.blood").write_text(source_row["manifest"], encoding="utf-8")
        check = run_cmd((*compiler, "--db", ".blood_store", "check"), cwd=root)
        diagnostic = (check.stderr + "\n" + check.stdout).strip()
        rejected = re.search(r"^\[\w+\] rejected (\w+):", diagnostic, re.M)
        if (check.returncode != 1 or not rejected or "main.blood" not in diagnostic
                or rejected[1] in {"internal_error", "store_error"}):
            raise RuntimeError(f"Expected a compiler rejection for {source_row['id']}: {diagnostic[:200]}")
        # Exclude host-dependent cache warnings and user paths before the diagnostic.
        diagnostic = diagnostic[rejected.start() :]
        tests = run_cmd((*compiler, "--db", ".blood_store", "test"), cwd=root)
        if tests.returncode not in (1, 2):
            raise RuntimeError(f"Expected test refusal for {source_row['id']}")
        (root / "main.blood").write_text(fixed + "\n", encoding="utf-8")
        passed = run_cmd((*compiler, "--db", ".blood_store", "test"), cwd=root)
        if not passed.ok or not re.search(r"\bpassed=[1-9]\d* failed=0 skipped=0 refused=0", passed.stdout + passed.stderr):
            raise RuntimeError(f"Expected passing tests for {source_row['id']}")
    body = [
        {"role": "user", "content": "Fix main.blood. Return the complete corrected module with tests preserved."},
        {"role": "assistant", "content": f"```blood\n{draft}\n```"},
        {"role": "user", "content": "blood check (exit 1)\n" + diagnostic},
    ]
    direct = {
        **source_row,
        "id": "fix-" + Path(source_row["source_file"]).stem,
        "kind": "compiler_repair",
        "mask_prior_assistant_turns": True,
        "diagnostic_code": rejected[1],
        "teacher_messages": [source_row["teacher_messages"][0], *body],
        "student_messages": [source_row["student_messages"][0], *body],
    }

    # Grow a line-sized patch until the bad span is unique in the draft.
    left, right = fixed.split(old)
    before = left.rsplit("\n", 1)[-1]
    after = right.split("\n", 1)[0]
    broken_line, fixed_line = before + new + after, before + old + after
    if draft.count(broken_line) != 1:
        broken_line, fixed_line = draft, fixed
    edit = _distill_edit(
        direct, draft, broken_line, fixed_line,
        "Repair main.blood, preserving tests. blood check (exit 1)\n" + diagnostic, full_context,
    )
    return direct, edit


def export_distill_pack(
    out_path: Path,
    *,
    skill_path: Path,
    extra_docs: tuple[Path, ...] = (),
    examples_dir: Path | None = None,
    max_example_chars: int = 2500,
    source_dirs: tuple[Path, ...] = (),
    max_chunk_chars: int = 3200,
    repair_logs: tuple[Path, ...] = (),
    include_repairs: bool = True,
    include_opencode_style: bool = True,
    blood_cmd: str = "blood",
    mutations_path: Path | None = None,
) -> int:
    """Export train-only rows after checking full prompts, targets and replayed workspaces."""
    from .catalog import heldout_family_ids
    from .families import quarantined_parent, source_family_id

    heldout = heldout_family_ids()

    collisions = check_train_eval_overlap(ngram=8)
    if collisions:
        raise RuntimeError(f"Refusing to export distill pack with train/eval overlap: {collisions[:3]}")
    docs = [(p.name, p.read_text(encoding="utf-8").strip()) for p in (skill_path, *extra_docs)]
    _require_clean(docs)
    full_context = "\n\n".join(text for _, text in docs)
    teacher_sys = (
        "You are writing valid, self-contained Blood code. Follow the Blood "
        "language skill below carefully and reply with a single ```blood code block.\n\n"
        + full_context
    )
    records: list[dict] = []

    def direct(
        rid: str, kind: str, family: str, family_id: str, prompt: str, code: str, *,
        source_file: str = "", history: list[dict] | None = None,
    ) -> dict:
        body = [{"role": "user", "content": prompt}, *(history or [])]
        source = code.strip()
        row = {
            "id": rid, "kind": kind, "split": Split.TRAIN.value, "family": family, "family_id": family_id,
            "mask_prior_assistant_turns": bool(history),
            "teacher_messages": [{"role": "system", "content": teacher_sys}, *body],
            "student_messages": [{"role": "system", "content": TINY_ANCHOR}, *body],
            "target_completion": f"```blood\n{source}\n```",
            "manifest": _corpus_manifest(source_file),
            "fixed_sha256": hashlib.sha256((source + "\n").encode()).hexdigest(),
        }
        if source_file:
            row["source_file"] = source_file
        records.append(row)
        return row

    train_by_id = {t.id: t for t in get_tasks(split=Split.TRAIN) if t.family_id not in heldout}
    for task in train_by_id.values():
        if task.reference_solution.strip():
            prompt = build_messages(task, ContextMode.TINY_ANCHOR)[1]["content"]
            direct(task.id, "train_task", task.family.value, task.family_id, prompt, task.reference_solution)

    if include_repairs:
        for rid, instr, broken, fixed in ANTI_RUST_REPAIRS:
            prompt = f"{instr}\n\nBroken code:\n```blood\n{broken}\n```"
            direct(rid, "anti_rust_repair", "syntax_repair", rid, prompt, fixed)

    for log_path in repair_logs:
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            run = json.loads(line)
            task_id = run.get("task_id", "")
            if task_id not in train_by_id or run.get("split") != Split.TRAIN.value:
                raise RuntimeError(f"Refusing to import held-out task `{task_id}` from repair log {log_path}")
            task = train_by_id[task_id]
            for idx, attempt in enumerate(run.get("attempts", []), 1):
                grade = attempt.get("grade", {})
                if (grade.get("check_ok") and grade.get("test_ok")
                        and grade.get("negative_rejects_ok") is not False and grade.get("interface_ok") is not False):
                    continue
                broken = str(attempt.get("extracted_code") or "").strip()
                diagnostic = str(grade.get("diagnostic") or "").strip()
                # A model-reported success is not evidence of a correct repair.
                fixed = task.reference_solution.strip()
                if not fixed or not broken or not diagnostic or broken == fixed:
                    continue
                messages = build_messages(
                    task, ContextMode.TINY_ANCHOR, prior_code=broken, prior_diagnostic=diagnostic,
                )
                row = direct(
                    f"repair-log-{task.id}-a{idx}", "compiler_repair", task.family.value,
                    task.family_id, messages[1]["content"], fixed, history=messages[2:],
                )
                row["source_model"] = str(run.get("model", ""))
                if include_opencode_style:
                    records.append(_distill_edit(
                        row, broken, broken, fixed, messages[1]["content"] + "\n\n" + diagnostic, full_context,
                    ))

    if examples_dir is not None:
        for path in sorted(examples_dir.glob("*.blood")):
            code = path.read_text(encoding="utf-8").strip()
            if (not code or (max_example_chars > 0 and len(code) > max_example_chars)
                    or source_family_id(path.name) in heldout or quarantined_parent(path.name, code)):
                continue
            declarations = "\n".join(line for line in code.splitlines() if line.startswith("pub "))
            prompt = f"Write an idiomatic Blood v0.0.28 example (`{path.name}`).\n{declarations}"
            direct(f"example-{path.stem}", "example_program", "bundled_example",
                   source_family_id(path.name), prompt, code, source_file=path.name)

    compiler = _distill_compiler(blood_cmd)
    mutations: dict[str, tuple[str, str]] = {}
    if mutations_path is not None:
        for line in mutations_path.read_text(encoding="utf-8").splitlines():
            stem, good, bad = line.split("|")
            if stem in mutations:
                raise ValueError(f"Duplicate mutation for {stem}")
            mutations[stem] = good, bad.replace("\\n", "\n")

    seen: set[Path] = set()
    repairs = []
    for root in source_dirs:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in sorted(root.rglob("*.blood")):
            rel = path.relative_to(root)
            if any(part in _SKIP_SOURCE_DIRS or part.startswith(".") for part in rel.parts):
                continue
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            name = rel.as_posix()
            code = path.read_text(encoding="utf-8").strip()
            mutation = mutations.pop(path.stem, None)
            # Screen the whole parent before any derivatives, including mutations.
            if (not code or source_family_id(name) in heldout or quarantined_parent(name, code)
                    or check_records_eval_overlap([(name, code)])):
                continue
            chunks = _chunk_blood_source(code, max_chunk_chars=max_chunk_chars)
            if mutation and len(chunks) != 1:
                raise ValueError(f"Mutation requires a standalone parent: {name}")
            slug = re.sub(r"[^A-Za-z0-9]+", "-", name.removesuffix(".blood")).strip("-").lower()
            for i, chunk in enumerate(chunks, 1):
                rid = f"src-{slug}-c{i}" if len(chunks) > 1 else f"src-{slug}"
                signatures = [line for line in chunk.splitlines() if _TOPLEVEL_DECL_RE.match(line)]
                prompt = (
                    f"Implement the following Blood v0.0.28 module from `{name}` (part {i}/{len(chunks)}):\n"
                    "```blood\n" + "\n".join(signatures[:10]) + "\n```"
                )
                row = direct(rid, "source_chunk", "real_blood_source", source_family_id(name),
                             prompt, chunk, source_file=name)
                if include_opencode_style and (span := _extract_first_fn_span(chunk)):
                    fn, full, stub = span
                    records.append(_distill_edit(
                        row, chunk.replace(full, stub, 1), stub, full,
                        f"Implement `{fn}` in `main.blood` so the module passes `blood check`.", full_context,
                    ))
                if mutation:
                    repairs.append((row, mutation))
    if mutations:
        raise ValueError(f"Mutation parents not found: {sorted(mutations)}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        for fixed, edit in pool.map(lambda pair: _mutation_repair(*pair, compiler, full_context), repairs):
            records.append(fixed)
            if include_opencode_style:
                records.append(edit)
        if len({r["id"] for r in records}) != len(records):
            raise ValueError("Duplicate record IDs in distillation pack")
        _require_clean([
            (row["id"], _distill_text(field))
            for row in records
            for field in [*row["student_messages"], *row["teacher_messages"],
                          row.get("tools", []), row["target_completion"]]
        ])
        # Validate the output of serialization, then promote only a complete verified file.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
            pending = Path(tmp) / "pack.jsonl"
            with pending.open("w", encoding="utf-8", newline="\n") as stream:
                for row in records:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            with pending.open(encoding="utf-8") as stream:
                for _ in pool.map(lambda line: _check_distill_row(json.loads(line), compiler), stream):
                    pass
            pending.replace(out_path)
    return len(records)
