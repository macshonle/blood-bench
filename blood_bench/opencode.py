"""OpenCode-exact multi-turn tool-use harness (`--harness opencode`).

Mirrors OpenCode's built-in tool palette for local (non-GPT) models:
`read`, `grep`, `glob`, `edit` (exact unique match), `write`, `shell`, and `skill`.
Tracks `edit_success_rate`, tool turns to green, and on-demand `skill` loading.
"""

from __future__ import annotations

import difflib
import json
import re
import shlex
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .catalog import TINY_ANCHOR_OPENCODE
from .runner import (
    PACKAGE_MANIFEST,
    distractor_prefix,
    grade_shadow_pair,
    grade_solution,
    parse_blood_cmd,
    run_cmd,
)
from .schema import (
    AttemptRecord,
    ContextMode,
    GradeResult,
    HarnessMode,
    ShadowGradeResult,
    Task,
    TaskRun,
    ToolCallRecord,
)

TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

# Match anomalyco/opencode packages/opencode/src/tool/truncate.ts defaults.
OPENCODE_MAX_LINES = 2000
OPENCODE_MAX_BYTES = 50 * 1024  # 50 KiB
OPENCODE_GLOB_LIMIT = 100

OPENCODE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file inside the workspace with 1-indexed line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside the workspace."},
                    "offset": {"type": "integer", "description": "1-indexed start line (default 1)."},
                    "limit": {"type": "integer", "description": "Maximum number of lines to read (default 200)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search workspace files using a Python regular expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression pattern to search for."},
                    "path": {"type": "string", "description": "Optional relative file or directory (default '.')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "List workspace files matching a glob pattern (e.g. '*.blood').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern relative to workspace root."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Surgically replace an exact, unique substring (`oldString`) with `newString` in a file. "
                "Fails if `oldString` appears 0 times or more than once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the file to edit."},
                    "oldString": {"type": "string", "description": "Exact existing text to replace (must match uniquely)."},
                    "newString": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "oldString", "newString"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a writable file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the file to write."},
                    "content": {"type": "string", "description": "Full file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": (
                "Run a shell command inside the workspace (for example `blood --db .blood_store check` "
                "or `blood --db .blood_store test`)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command line to execute inside the workspace."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skill",
            "description": "Load an on-demand language skill document from `.opencode/skills/<name>/SKILL.md`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Skill name (e.g. 'blood')."},
                },
                "required": ["name"],
            },
        },
    },
]


@dataclass
class ModelTurn:
    """Normalized assistant turn supporting native tool_calls or text fallback."""

    content: str
    tool_calls: list[dict[str, Any]]
    wall_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    effective_max_tokens: int | None = None
    effective_temperature: float | None = None


def parse_fallback_tool_calls(content: str) -> list[dict[str, Any]]:
    """Extract `<tool_call>{...}</tool_call>` blocks for local servers without native tool_calls."""
    calls: list[dict[str, Any]] = []
    for idx, match in enumerate(TOOL_CALL_TAG_RE.finditer(content), start=1):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        name = payload.get("name")
        arguments = payload.get("arguments", {})
        if not isinstance(name, str) or not name.strip():
            continue
        if isinstance(arguments, dict):
            arg_str = json.dumps(arguments, ensure_ascii=False)
        elif isinstance(arguments, str):
            arg_str = arguments
        else:
            arg_str = "{}"
        calls.append(
            {
                "id": f"call_fallback_{idx}",
                "type": "function",
                "function": {"name": name.strip(), "arguments": arg_str},
            }
        )
    return calls


class OpenCodeWorkspace:
    """Temporary workspace. The host shell requires an external sandbox for untrusted code."""

    PROTECTED_FILES: frozenset[str] = frozenset({"tests.blood", "package.blood"})
    IGNORED_DIRS: tuple[str, ...] = (".blood_store", "__pycache__", "target")

    def __init__(
        self,
        root: Path,
        *,
        task: Task | None = None,
        files: dict[str, str] | None = None,
        protected_files: frozenset[str] | None = None,
        blood_cmd: str = "blood",
        skill_text: str | None = None,
        shell_timeout_s: float = 30.0,
        max_output_lines: int = OPENCODE_MAX_LINES,
        max_output_bytes: int = OPENCODE_MAX_BYTES,
    ) -> None:
        self.root = root.resolve()
        self.task = task
        self.blood_cmd = blood_cmd
        self.shell_timeout_s = shell_timeout_s
        self.max_output_lines = max_output_lines
        self.max_output_bytes = max_output_bytes
        self.edit_calls = 0
        self.edit_successes = 0
        self.skill_loaded = False
        self._tool_output_seq = 0
        self._protected_files = protected_files if protected_files is not None else self.PROTECTED_FILES

        if task is not None:
            (self.root / "package.blood").write_text(PACKAGE_MANIFEST, encoding="utf-8")
            stub = (
                "// Implement the required public interface below in Blood v0.0.28.\n"
                + task.signature_hint.strip()
                + "\n"
            )
            (self.root / "main.blood").write_text(stub, encoding="utf-8")
            tests_src = "namespace bench_task\n\n" + task.test_harness.lstrip()
            (self.root / "tests.blood").write_text(tests_src, encoding="utf-8")
        elif files is not None:
            for rel_path, content in files.items():
                dest = self._resolve_safe(rel_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
        else:
            raise ValueError("OpenCodeWorkspace requires either `task` or `files`.")

        if skill_text and skill_text.strip():
            skill_dir = self.root / ".opencode" / "skills" / "blood"
            skill_dir.mkdir(parents=True, exist_ok=True)
            (skill_dir / "SKILL.md").write_text(skill_text.strip() + "\n", encoding="utf-8")

    @property
    def edit_success_rate(self) -> float | None:
        if self.edit_calls == 0:
            return None
        return self.edit_successes / self.edit_calls

    def read_main_code(self) -> str:
        return (self.root / "main.blood").read_text(encoding="utf-8")

    def submission(self, original: dict[str, str]) -> tuple[dict[str, str], str]:
        """Copy only declared, editable regular files. Keep tests and manifests pristine."""
        files = original.copy()
        changes = []
        for name in sorted(original.keys() - self._protected_files):
            path = self.root / name
            if not path.is_file() or path.resolve() != path:
                del files[name]
            else:
                files[name] = path.read_text(encoding="utf-8", errors="replace")
            if files.get(name) != original[name]:
                changes.extend(difflib.unified_diff(
                    original[name].splitlines(keepends=True),
                    files.get(name, "").splitlines(keepends=True),
                    fromfile=f"a/{name}", tofile=f"b/{name}" if name in files else "/dev/null",
                ))
        return files, "".join(changes)

    def _resolve_safe(self, rel_path: str) -> Path:
        target = (self.root / rel_path).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return target

    def _is_protected(self, target: Path) -> bool:
        rel = target.relative_to(self.root).as_posix()
        return rel in self._protected_files or rel.startswith(".opencode/")

    def _is_ignored(self, rel_posix: str) -> bool:
        return any(part in self.IGNORED_DIRS for part in rel_posix.split("/"))

    def _truncate_output(self, text: str, *, direction: str = "head") -> str:
        """Enforce OpenCode's central Truncate.output() policy (2,000 lines / 50 KiB).

        When truncated, saves the full untruncated output to `.opencode/tool-output/`
        and appends a hint so the model can inspect it with `read` or `grep`.
        """
        raw_bytes = text.encode("utf-8")
        lines = text.splitlines()
        if len(lines) <= self.max_output_lines and len(raw_bytes) <= self.max_output_bytes:
            return text

        self._tool_output_seq += 1
        out_dir = self.root / ".opencode" / "tool-output"
        out_dir.mkdir(parents=True, exist_ok=True)
        rel_saved = f".opencode/tool-output/tool_{self._tool_output_seq:04d}.txt"
        (self.root / rel_saved).write_text(text, encoding="utf-8")

        kept: list[str] = []
        kept_bytes = 0
        seq = reversed(lines) if direction == "tail" else iter(lines)
        for ln in seq:
            ln_bytes = len(ln.encode("utf-8")) + (1 if kept else 0)
            if len(kept) >= self.max_output_lines or (kept_bytes + ln_bytes > self.max_output_bytes and kept):
                break
            if kept_bytes + ln_bytes > self.max_output_bytes:
                # Single line exceeds byte cap; slice to fit cleanly on UTF-8 boundary.
                clipped = ln.encode("utf-8")[-self.max_output_bytes:] if direction == "tail" else ln.encode("utf-8")[:self.max_output_bytes]
                kept.append(clipped.decode("utf-8", errors="ignore"))
                kept_bytes = len(clipped)
                break
            kept.append(ln)
            kept_bytes += ln_bytes
        if direction == "tail":
            kept.reverse()

        omitted_lines = max(0, len(lines) - len(kept))
        omitted_bytes = max(0, len(raw_bytes) - kept_bytes)
        notice = (
            f"...[{omitted_lines} lines / {omitted_bytes} bytes truncated; "
            f"full output saved to `{rel_saved}` — use `read` (offset/limit) or `grep` to inspect]"
        )
        body = "\n".join(kept)
        return f"{notice}\n{body}" if direction == "tail" else f"{body}\n{notice}"

    def dispatch(self, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        """Execute one OpenCode tool call and return `(ok, output_text)`."""
        if name == "read":
            ok, out = self._tool_read(arguments)
        elif name == "grep":
            ok, out = self._tool_grep(arguments)
        elif name == "glob":
            ok, out = self._tool_glob(arguments)
        elif name == "edit":
            ok, out = self._tool_edit(arguments)
        elif name == "write":
            ok, out = self._tool_write(arguments)
        elif name == "shell":
            ok, out = self._tool_shell(arguments)
        elif name == "skill":
            ok, out = self._tool_skill(arguments)
        else:
            return False, f"Error: unknown tool `{name}`."
        direction = "tail" if name == "shell" else "head"
        return ok, self._truncate_output(out, direction=direction)

    def _tool_read(self, args: dict[str, Any]) -> tuple[bool, str]:
        rel = str(args.get("path", "")).strip()
        if not rel:
            return False, "Error: `path` is required."
        try:
            target = self._resolve_safe(rel)
        except ValueError as exc:
            return False, f"Error: {exc}"
        if not target.is_file():
            return False, f"Error: file not found: {rel}"
        offset = max(1, int(args.get("offset", 1) or 1))
        limit = max(1, min(500, int(args.get("limit", 200) or 200)))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        sliced = lines[offset - 1 : offset - 1 + limit]
        if not any(line.strip() for line in sliced):
            return False, "Error: no nonempty lines in requested span."
        numbered = [f"{offset + i}: {line}" for i, line in enumerate(sliced)]
        end_line = offset + len(sliced) - 1
        if end_line < len(lines):
            numbered.append(f"(showing lines {offset}-{end_line} of {len(lines)}; use offset={end_line + 1} to read more)")
        return True, "\n".join(numbered)

    def _tool_grep(self, args: dict[str, Any]) -> tuple[bool, str]:
        pattern = str(args.get("pattern", ""))
        rel = str(args.get("path", ".") or ".")
        if not pattern:
            return False, "Error: `pattern` is required."
        try:
            rx = re.compile(pattern)
            target = self._resolve_safe(rel)
        except (re.error, ValueError) as exc:
            return False, f"Error: {exc}"
        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        hits: list[str] = []
        for fpath in files:
            rel_name = fpath.relative_to(self.root).as_posix()
            if self._is_ignored(rel_name):
                continue
            for idx, line in enumerate(fpath.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                if rx.search(line):
                    hits.append(f"{rel_name}:{idx}: {line}")
                    if len(hits) >= 100:
                        return True, "\n".join(hits) + "\n... (truncated to 100 matches; use a narrower pattern)"
        return True, "\n".join(hits) if hits else "(no matches)"

    def _tool_glob(self, args: dict[str, Any]) -> tuple[bool, str]:
        pattern = str(args.get("pattern", "")).strip()
        if not pattern:
            return False, "Error: `pattern` is required."
        matches = sorted(
            p.relative_to(self.root).as_posix()
            for p in self.root.glob(pattern)
            if p.is_file() and not self._is_ignored(p.relative_to(self.root).as_posix())
        )
        if len(matches) > OPENCODE_GLOB_LIMIT:
            kept = matches[:OPENCODE_GLOB_LIMIT]
            return True, "\n".join(kept) + f"\n... (truncated to {OPENCODE_GLOB_LIMIT} of {len(matches)} matches; use a narrower pattern)"
        return True, "\n".join(matches) if matches else "(no matching files)"

    def _tool_edit(self, args: dict[str, Any]) -> tuple[bool, str]:
        self.edit_calls += 1
        rel = str(args.get("path", "")).strip()
        old_str = args.get("oldString")
        new_str = args.get("newString")
        if not rel or not isinstance(old_str, str) or not isinstance(new_str, str):
            return False, "Error: `path`, `oldString`, and `newString` are required strings."
        try:
            target = self._resolve_safe(rel)
        except ValueError as exc:
            return False, f"Error: {exc}"
        if self._is_protected(target):
            return False, f"Error: `{rel}` is read-only in this benchmark workspace."
        if not target.is_file():
            return False, f"Error: file not found: {rel}"
        text = target.read_text(encoding="utf-8")
        count = text.count(old_str)
        if count == 0:
            return False, f"Error: `oldString` not found in `{rel}`."
        if count > 1:
            return False, f"Error: `oldString` matched {count} times in `{rel}`; provide more surrounding context."
        updated = text.replace(old_str, new_str, 1)
        target.write_text(updated, encoding="utf-8")
        self.edit_successes += 1
        return True, f"Edited `{rel}` (1 exact replacement)."

    def _tool_write(self, args: dict[str, Any]) -> tuple[bool, str]:
        rel = str(args.get("path", "")).strip()
        content = args.get("content")
        if not rel or not isinstance(content, str):
            return False, "Error: `path` and `content` are required."
        try:
            target = self._resolve_safe(rel)
        except ValueError as exc:
            return False, f"Error: {exc}"
        if self._is_protected(target):
            return False, f"Error: `{rel}` is read-only in this benchmark workspace."
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return True, f"Wrote `{rel}` ({len(content)} chars)."

    def _tool_shell(self, args: dict[str, Any]) -> tuple[bool, str]:
        command = str(args.get("command", "")).strip()
        if not command:
            return False, "Error: `command` is required."
        try:
            argv = list(shlex.split(command))
        except ValueError as exc:
            return False, f"Error: invalid command syntax: {exc}"
        if not argv:
            return False, "Error: empty command."
        if argv[0] == "blood":
            argv = [*parse_blood_cmd(self.blood_cmd), *argv[1:]]
        outcome = run_cmd(tuple(argv), cwd=self.root, timeout_s=self.shell_timeout_s)
        parts = [f"exit_code={outcome.returncode}"]
        if outcome.stdout.strip():
            parts.append("stdout:\n" + outcome.stdout.strip())
        if outcome.stderr.strip():
            parts.append("stderr:\n" + outcome.stderr.strip())
        if outcome.timed_out:
            parts.append("(timed out)")
        return outcome.ok, "\n".join(parts)

    def _tool_skill(self, args: dict[str, Any]) -> tuple[bool, str]:
        name = str(args.get("name", "")).strip()
        if not name or "/" in name or "\\" in name or ".." in name:
            return False, f"Error: invalid skill name `{name}`."
        skill_file = self.root / ".opencode" / "skills" / name / "SKILL.md"
        if not skill_file.is_file():
            return False, f"Error: skill `{name}` is not installed in `.opencode/skills/`."
        self.skill_loaded = True
        return True, skill_file.read_text(encoding="utf-8")


def build_opencode_messages(
    task: Task,
    mode: ContextMode,
    *,
    skill_text: str | None = None,
    enable_skill_tool: bool = True,
    distractor_tokens: int = 0,
) -> list[dict[str, Any]]:
    """Build initial system + user messages for the OpenCode tool-loop harness."""
    tool_list = (
        "`read`, `grep`, `glob`, `edit`, `write`, `shell`, `skill`"
        if enable_skill_tool
        else "`read`, `grep`, `glob`, `edit`, `write`, `shell`"
    )
    harness_note = (
        "You are operating inside an OpenCode workspace containing `package.blood`, `main.blood` (stub), "
        "and `tests.blood` (read-only tests). All file paths are relative to the workspace root "
        "(for example `main.blood` or `tests.blood`); do not use `/workspace` or absolute paths. "
        f"Use the provided tools ({tool_list}) to implement the required Blood v0.0.28 code in `main.blood` "
        "and verify it with `shell` (`blood --db .blood_store check` and `blood --db .blood_store test`). "
        "Stop calling tools once all checks and tests pass."
    )
    if mode is ContextMode.FULL_SKILL:
        if not skill_text or not skill_text.strip():
            raise ValueError("ContextMode.FULL_SKILL requires non-empty skill_text")
        system = harness_note + "\n\n" + skill_text.strip()
    elif mode is ContextMode.TINY_ANCHOR:
        system = TINY_ANCHOR_OPENCODE + "\n\n" + harness_note
    else:
        system = harness_note

    user_parts = [
        f"Task: {task.title}",
        task.prompt,
        "Required public interface in `main.blood`:\n```blood\n" + task.signature_hint + "\n```",
    ]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": distractor_prefix(distractor_tokens) + "\n\n".join(user_parts)},
    ]


def chat_complete_tools(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] = OPENCODE_TOOLS,
    api_key: str = "",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    seed: int = 421,
    timeout_s: float = 120.0,
) -> ModelTurn:
    """OpenAI-compatible /v1/chat/completions client with OpenCode tool definitions."""
    url = base_url.rstrip("/") + "/chat/completions"
    is_reasoning = model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
    if is_reasoning:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "reasoning_effort": "none",
            "max_completion_tokens": max(max_tokens, 4096),
            "seed": seed,
        }
    else:
        payload = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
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
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    wall_ms = int((time.perf_counter() - t0) * 1000)

    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []
    if not tool_calls and content:
        tool_calls = parse_fallback_tool_calls(content)
    usage = data.get("usage") or {}
    return ModelTurn(
        content=content,
        tool_calls=tool_calls,
        wall_ms=wall_ms,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        finish_reason=str(choice.get("finish_reason") or ""),
        effective_max_tokens=payload.get("max_completion_tokens", payload.get("max_tokens")),
        effective_temperature=payload.get("temperature"),
    )


def _estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += max(1, len(json.dumps(msg, ensure_ascii=False)) // 4)
    return total


def evaluate_task_opencode(
    task: Task,
    *,
    mode: ContextMode,
    model: str,
    turn_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], ModelTurn],
    skill_text: str | None = None,
    enable_skill_tool: bool = True,
    max_turns: int = 24,
    distractor_tokens: int = 0,
    blood_cmd: str = "blood",
    timeout_s: float = 30.0,
    grade_fn: Callable[[Task, str], GradeResult] | None = None,
) -> TaskRun:
    """Run an OpenCode-exact multi-turn tool loop on one Blood task and grade `main.blood`."""
    grader = grade_fn or (lambda t, c: grade_solution(t, c, blood_cmd=blood_cmd, timeout_s=timeout_s))
    active_tools = (
        OPENCODE_TOOLS
        if enable_skill_tool
        else [t for t in OPENCODE_TOOLS if t["function"]["name"] != "skill"]
    )
    messages = build_opencode_messages(
        task, mode, skill_text=skill_text, enable_skill_tool=enable_skill_tool,
        distractor_tokens=distractor_tokens,
    )
    trace: list[ToolCallRecord] = []
    total_model_ms = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    last_finish_reason = ""
    last_content = ""
    turns_used = 0
    if max_turns < 1:
        raise ValueError("max_turns must be positive")

    with tempfile.TemporaryDirectory(prefix=f"blood_oc_{task.id}_") as tmp:
        ws = OpenCodeWorkspace(
            Path(tmp),
            task=task,
            blood_cmd=blood_cmd,
            skill_text=skill_text if enable_skill_tool else None,
            shell_timeout_s=timeout_s,
        )
        for turn_idx in range(1, max_turns + 1):
            turns_used = turn_idx
            turn = turn_fn(messages, active_tools)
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
                raw_args = fn_obj.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError as exc:
                        parsed_args = {}
                        ok, result_text = False, f"Error: malformed JSON arguments: {exc}"
                        trace.append(
                            ToolCallRecord(
                                turn=turn_idx,
                                tool=tool_name,
                                ok=False,
                                wall_ms=0,
                                summary=result_text[:120],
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
                        continue
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}

                t0 = time.perf_counter()
                ok, result_text = ws.dispatch(tool_name, parsed_args)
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

        final_code = ws.read_main_code()
        grade = grader(task, final_code)
        shadow: ShadowGradeResult | None = None
        if (
            grade_fn is None
            and task.shadow_scaffold_refined
            and task.shadow_scaffold_unrefined
            and task.shadow_fn_name
        ):
            shadow = grade_shadow_pair(task, code=final_code, blood_cmd=blood_cmd, timeout_s=timeout_s)
        prompt_tokens_est = _estimate_messages_tokens(messages)
        attempt = AttemptRecord(
            attempt=1,
            raw_response=last_content,
            extracted_code=final_code,
            grade=grade,
            prompt_tokens_est=prompt_tokens_est,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            finish_reason=last_finish_reason,
            effective_max_tokens=turn.effective_max_tokens,
            effective_temperature=turn.effective_temperature,
            wall_ms=total_model_ms,
            shadow=shadow,
        )
        return TaskRun(
            task_id=task.id,
            split=task.split.value,
            family=task.family.value,
            context_mode=mode.value,
            model=model,
            passed=grade.passed,
            attempts=[attempt],
            harness=HarnessMode.OPENCODE.value,
            tool_turns=turns_used,
            edit_calls=ws.edit_calls,
            edit_successes=ws.edit_successes,
            edit_success_rate=ws.edit_success_rate,
            skill_loaded=ws.skill_loaded,
            tool_trace=trace,
        )
