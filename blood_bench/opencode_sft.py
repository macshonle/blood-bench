"""Pinned OpenCode ingestion with question-level grouping and action supervision."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .control_tasks import CONTROL_OPENCODE_TOOLS
from .plan_tasks import OPENCODE_PLAN_TOOLS_NO_SKILL, OPENCODE_PLAN_TOOLS_WITH_SKILL, parse_plan_json
from .supervision import supervised_turns

DEFAULT_DATASET_ID = "nvidia/Nemotron-SFT-OpenCode-v1"
DEFAULT_REVISION = "556d5237acff203f3e1a0be49428634c3606cda2"
DEFAULT_SUBSETS = ("general", "agent_skills", "agent_skills_question_tool", "question_tool")
PLAN_CATEGORIES = {"planning_and_task_structuring", "architecture_and_design", "requirements_clarification"}
PLAN, BUILD = "opencode_plan", "opencode_build"
_BLOOD = re.compile(r"\bblood\b|blood_bench|\bbench_task\b", re.I)
_MUTATIONS = {"edit", "write", "bash", "shell"}
_READ_ALIASES = {"read_file": "read", "list": "glob", "find_files": "glob",
                 "search": "grep", "ripgrep": "grep"}
# The agent_skills split can read named guides. Keep the runtime schema,
# without advertising a target-language guide in non-Blood supervision.
_SKILL = copy.deepcopy(next(t for t in OPENCODE_PLAN_TOOLS_WITH_SKILL if t["function"]["name"] == "skill"))
_SKILL["function"]["parameters"]["properties"]["name"]["description"] = "Installed skill name."
_WORKSPACE = re.compile(r"^/workspace/data/swe/generated/[^/]+/[a-f\d-]{36}/")


@dataclass(frozen=True)
class SliceSummary:
    slice_name: str
    train_count: int
    holdout_count: int
    train_path: Path
    holdout_path: Path
    train_sha256: str
    holdout_sha256: str
    funnel: dict[str, int]


class EmptySliceError(ValueError):
    def __init__(self, funnel: Counter):
        self.funnel = dict(funnel)
        super().__init__("Insufficient train, holdout or action supervision: " + json.dumps(self.funnel, sort_keys=True))


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _question(rec: dict) -> str:
    raw = rec.get("question") or next(
        (m.get("content") for m in rec.get("messages", []) if m.get("role") == "user"), ""
    )
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("missing_question")
    return " ".join(unicodedata.normalize("NFKC", raw).casefold().split())


def _has_blood_contamination(value: object) -> bool:
    if isinstance(value, dict):
        return any(_has_blood_contamination(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_blood_contamination(v) for v in value)
    if isinstance(value, str):
        if _BLOOD.search(value):
            return True
        # Arguments are often JSON strings with escaped Unicode.
        if value.lstrip().startswith(("{", "[")):
            try:
                return _has_blood_contamination(json.loads(value))
            except json.JSONDecodeError:
                pass
    return False


def _tool_name(raw: str) -> str:
    name = raw.strip().lower()
    return _READ_ALIASES.get(name, name)


def _action(call: dict, palette: dict, plan: bool, index: int) -> dict:
    fn = call.get("function") or {}
    name = _tool_name(fn.get("name", ""))
    if plan and name in _MUTATIONS:
        raise ValueError("plan_mutation")
    if name == "question":
        raise ValueError("question_tool")
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            raise ValueError("invalid_arguments") from None
    if not isinstance(args, dict):
        raise ValueError("invalid_arguments")
    args = dict(args)
    if name == "bash":
        name = "shell"
        args.pop("description", None)
    if name not in palette:
        raise ValueError("unsupported_tool")
    # Aliases must satisfy the destination schema exactly. Never invent a
    # glob for a directory listing or discard search options.
    if "filePath" in args:
        if "path" in args:
            raise ValueError("ambiguous_path")
        args["path"] = args.pop("filePath")
    schema = palette[name]
    props = schema["properties"]
    if set(args) - props.keys() or set(schema["required"]) - args.keys():
        raise ValueError("invalid_arguments")
    for key, value in args.items():
        if props[key]["type"] == "integer":
            if type(value) is not int or value < 1:
                raise ValueError("invalid_arguments")
        elif not isinstance(value, str) or (not value and key not in {"newString", "content"}):
            raise ValueError("invalid_arguments")
        elif re.search(r"</?(?:parameter|function|tool_call)\b", value):
            raise ValueError("ambiguous_xml")
    if name == "skill" and not re.fullmatch(r"[\w-]+", args["name"]):
        raise ValueError("invalid_arguments")
    if name == "read" and args.get("limit", 1) > 500:
        raise ValueError("invalid_arguments")
    if "path" in args:
        path = _WORKSPACE.sub("", args["path"]).removeprefix("/workspace/")
        if not path or path.startswith("/") or ".." in PurePosixPath(path).parts or "\\" in path:
            raise ValueError("invalid_path")
        args["path"] = path
    return {"id": str(call.get("id") or f"call_{index}"), "type": "function",
            "function": {"name": name, "arguments": args}}


def _valid_plan(text: str) -> bool:
    plan = parse_plan_json(text) or {}
    steps, files = plan.get("steps"), plan.get("files_to_modify")
    return bool(isinstance(files, list) and files and all(isinstance(p, str) and p for p in files)
                and isinstance(steps, list) and steps
                and all(isinstance(s, dict) and isinstance(s.get("file"), str)
                        and isinstance(s.get("summary"), str) and s["summary"].strip() for s in steps)
                and {s["file"] for s in steps} == set(files)
                and isinstance(plan.get("verification_cmd"), str) and plan["verification_cmd"].strip())


def _trajectory(rec: dict, mode: str, *, require_plan_json: bool = False) -> tuple[list[dict], list[dict], int]:
    plan = mode == PLAN
    tools = [*OPENCODE_PLAN_TOOLS_NO_SKILL, _SKILL] if plan else CONTROL_OPENCODE_TOOLS
    palette = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    # Discard upstream system instructions advertising tools absent from this harness.
    system = "Use the workspace tools to implement the requested changes. Use relative paths."
    if plan:
        system = "Inspect the workspace with read-only tools. "
        system += ("Return a plan-json object with files_to_modify, steps (file and summary), and verification_cmd."
                   if require_plan_json else "Describe your proposed plan.")
    messages = [{"role": "system", "content": system}]
    pending = {}
    names = []
    for i, message in enumerate(rec["messages"]):
        role = message.get("role")
        value = message.get("content") or ""
        if message.get("function_call") or (role != "assistant" and message.get("tool_calls")):
            raise ValueError("invalid_call")
        if role == "system" and i == 0:
            continue
        if role == "tool":
            for result in value if isinstance(value, list) else [value]:
                cid = message.get("tool_call_id")
                tool_name = message.get("name")
                if isinstance(result, dict):
                    cid = result.get("toolCallId", cid)
                    tool_name = result.get("toolName", tool_name)
                    result = result.get("output", result)
                    if isinstance(result, dict) and "value" in result:
                        result = result["value"]
                if not cid and len(pending) == 1:
                    cid = next(iter(pending))
                if cid not in pending or (plan and tool_name and _tool_name(tool_name) != pending[cid]):
                    raise ValueError("unmatched_tool_result")
                messages.append({"role": "tool", "tool_call_id": cid, "name": pending.pop(cid),
                                 "content": result if isinstance(result, str) else _canonical(result)})
            continue
        if pending or role not in ("user", "assistant") or not isinstance(value, str):
            raise ValueError("invalid_turn_order")
        if role == "assistant" and re.search(r"<(?:tool_call|function=)|\"name\"\s*:\s*\"(?:edit|write|bash|shell|question)\"", value, re.I):
            raise ValueError("unstructured_action")
        entry = {"role": role, "content": value}
        for call in message.get("tool_calls") or []:
            action = _action(call, palette, plan, len(names))
            if role != "assistant" or action["id"] in pending:
                raise ValueError("invalid_call")
            names.append(action["function"]["name"])
            pending[action["id"]] = names[-1]
            entry.setdefault("tool_calls", []).append(action)
        messages.append(entry)
    if not names:
        raise ValueError("no_actions")
    if messages[1]["role"] != "user" or messages[-1]["role"] != "assistant":
        raise ValueError("invalid_turn_order")
    if plan:
        if pending:
            raise ValueError("missing_tool_result")
        if not messages[-1]["content"].strip():
            raise ValueError("empty_plan")
        if require_plan_json and not _valid_plan(messages[-1]["content"]):
            raise ValueError("missing_structured_plan")
        if "skill" not in names:
            tools = OPENCODE_PLAN_TOOLS_NO_SKILL
    if not plan and not set(names) & {"edit", "write", "shell"}:
        raise ValueError("no_build_actions")
    return messages, tools, len(names)


def iter_local_jsonl(paths: Iterable[Path], *, subset: str = "local") -> Iterator[tuple[str, dict]]:
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield subset, json.loads(line)


def iter_hf_streaming(*, dataset_id: str = DEFAULT_DATASET_ID, subsets: tuple[str, ...] = DEFAULT_SUBSETS,
                      revision: str = DEFAULT_REVISION) -> Iterator[tuple[str, dict]]:
    from datasets import load_dataset
    for subset in subsets:
        for row in load_dataset(dataset_id, "default", split=subset, streaming=True, revision=revision):
            yield subset, dict(row)


def export_opencode_slice(
    records: Iterable[tuple[str, dict[str, Any]]], *,
    slice_name: str, train_out: Path, holdout_out: Path, tokenizer: Any,
    max_train: int = 2000, max_holdout: int = 500, holdout_fraction: float = 0.005,
    max_seq_len: int = 2048, salt: str = "blood-bench-opencode-v2",
    require_plan_json: bool = False,
) -> SliceSummary:
    """Select deterministic variants from a common input population, independent of input order."""
    if slice_name not in (BUILD, PLAN) or not 0 < holdout_fraction < 1:
        raise ValueError("Invalid mode or holdout fraction")
    if min(max_train, max_holdout, max_seq_len) <= 0 or train_out.resolve() == holdout_out.resolve():
        raise ValueError("Require positive limits and separate output paths")
    with tempfile.TemporaryFile(mode="w+b") as spool:
        return _select(records, slice_name, train_out, holdout_out, tokenizer, max_train,
                       max_holdout, holdout_fraction, max_seq_len, salt, spool, require_plan_json)


def _select(records, slice_name, train_out, holdout_out, tokenizer, max_train,
            max_holdout, holdout_fraction, max_seq_len, salt, spool, require_plan_json) -> SliceSummary:
    # Keep only ranks and offsets in memory. Never execute upstream commands.
    counts = Counter(eligible=0)
    groups: dict[str, tuple[str, int]] = {}
    planning_groups = set()
    uids: dict[str, str] = {}
    excluded: set[str] = set()
    for subset, rec in records:
        counts["input"] += 1
        try:
            group = _hash(_question(rec))
            uid = str(rec.get("uuid") or rec.get("id") or group)
            other = uids.setdefault(uid, group)
            if other != group:
                excluded.update((other, group))
                raise ValueError("ambiguous_uuid")
            if _has_blood_contamination(rec):
                excluded.add(group)
                raise ValueError("blood_contamination")
            mode = PLAN if str(rec.get("question_category", "")).strip().lower() in PLAN_CATEGORIES else BUILD
            if mode == PLAN:
                planning_groups.add(group)
            if mode != slice_name:
                counts["other_mode"] += 1
                continue
            messages, tools, actions = _trajectory(rec, mode, require_plan_json=require_plan_json)
            item = {"id": uid, "uuid": uid, "family_id": group, "slice": mode, "subset": subset,
                    "messages": messages, "tools": tools, "tool_calls": actions}
            examples = supervised_turns(tokenizer, item, max_seq_len=max_seq_len)
            item["max_tokens"] = max(len(p) + len(t) for p, t in examples)
            item["supervised_tokens"] = sum(len(t) for _, t in examples)
        except ValueError as exc:
            reason = str(exc)
            counts[reason if re.fullmatch(r"[a-z_]{1,45}", reason) else "render_error"] += 1
            continue
        except (KeyError, TypeError, AttributeError, IndexError):
            counts["malformed_row"] += 1
            continue
        counts["eligible"] += 1
        # Rank after validation, so an invalid first variant cannot hide a good one.
        data = json.dumps(item, ensure_ascii=False)
        rank = _hash(data)
        if group not in groups or rank < groups[group][0]:
            groups[group] = rank, spool.tell()
            spool.write(data.encode() + b"\n")

    counts["duplicate_variants"] = counts["eligible"] - len(groups)
    outputs = {"train": [], "holdout": []}
    for group in sorted(groups):
        if group in excluded:
            counts["excluded_group"] += 1
            continue
        # Plan owns the entire question even if its variant is too long or
        # rejected. Both exports must scan the same pinned source population.
        if slice_name == BUILD and group in planning_groups:
            counts["reserved_for_plan"] += 1
            continue
        bucket = int(_hash(f"{salt}:{group}")[:16], 16) / 2**64
        split = "holdout" if bucket < holdout_fraction else "train"
        if len(outputs[split]) >= (max_train if split == "train" else max_holdout):
            counts["over_quota"] += 1
            continue
        spool.seek(groups[group][1])
        item = json.loads(spool.readline())
        outputs[split].append(json.dumps({**item, "split": split}, ensure_ascii=False) + "\n")
        counts[split] += 1
        counts[split + "_actions"] += item["tool_calls"]
    if any(not counts[k] for k in ("train", "holdout", "train_actions", "holdout_actions")):
        raise EmptySliceError(counts)
    for split, path in (("train", train_out), ("holdout", holdout_out)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(outputs[split]), encoding="utf-8", newline="\n")
    return SliceSummary(slice_name, counts["train"], counts["holdout"], train_out, holdout_out,
                        _hash("".join(outputs["train"])), _hash("".join(outputs["holdout"])), dict(counts))
