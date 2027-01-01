"""Streaming slicer & deterministic UUID-hash holdout for `nvidia/Nemotron-SFT-OpenCode-v1`.

Implements the non-Blood OpenCode training/holdout split described in STUDY.md
Section 4 for training `D_opencode` (harness/editing LoRA) and `O_plan`
(read-only architectural planning state offset):

- Deterministic SHA-256 UUID-hash partitioning guarantees zero train/holdout
  overlap independent of streaming order or subset interleaving.
- Defensive contamination filter drops any trajectory mentioning Blood
  (`blood check`, `.blood`, `blood-bench`) so `D_opencode` remains a pure
  non-Blood harness control for the 2x2 double-dissociation matrix.
- Supports both local `.jsonl` inputs (for offline unit tests and cached
  shards) and Hugging Face streaming (`datasets.load_dataset(..., streaming=True)`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DATASET_ID = "nvidia/Nemotron-SFT-OpenCode-v1"
DEFAULT_SUBSETS: tuple[str, ...] = (
    "general",
    "agent_skills",
    "agent_skills_question_tool",
    "question_tool",
)
PLAN_CATEGORIES: frozenset[str] = frozenset(
    {
        "planning_and_task_structuring",
        "architecture_and_design",
        "requirements_clarification",
    }
)
PLAN_SUBSETS: frozenset[str] = frozenset({"agent_skills_question_tool", "question_tool"})

_BLOOD_CONTAM_RE = re.compile(
    r"(?:\bblood-bench\b|\bblood\s+(?:check|test|map|run)\b|\.blood\b|blood_bench)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SliceSummary:
    slice_name: str
    train_count: int
    holdout_count: int
    skipped_blood_contamination: int
    skipped_filter: int
    train_path: Path
    holdout_path: Path
    train_sha256: str
    holdout_sha256: str


def is_holdout_uuid(
    uid: str,
    *,
    salt: str = "blood-bench-opencode-v1",
    holdout_fraction: float = 0.005,
) -> bool:
    """Return True if `uid` hashes deterministically into the withheld holdout bucket."""
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError(f"holdout_fraction must be in (0, 1), got {holdout_fraction}")
    digest = hashlib.sha256(f"{salt}:{uid}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return val < holdout_fraction


def _record_uid(rec: dict[str, Any]) -> str:
    for key in ("uuid", "id", "trajectory_id"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raw = json.dumps(rec.get("messages") or rec, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _extract_messages(rec: dict[str, Any]) -> list[dict[str, Any]]:
    msgs = rec.get("messages") or rec.get("conversations") or []
    if not isinstance(msgs, list):
        return []
    out: list[dict[str, Any]] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "").strip().lower()
        if role == "human":
            role = "user"
        elif role == "gpt":
            role = "assistant"
        if role not in ("system", "user", "assistant", "tool"):
            continue
        entry: dict[str, Any] = {
            "role": role,
            "content": "" if m.get("content") is None else str(m.get("content")),
        }
        if m.get("tool_calls"):
            entry["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            entry["tool_call_id"] = str(m["tool_call_id"])
        if m.get("name"):
            entry["name"] = str(m["name"])
        out.append(entry)
    return out


def _has_blood_contamination(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        text = str(m.get("content") or "")
        if _BLOOD_CONTAM_RE.search(text):
            return True
    return False


def _uses_question_tool(messages: list[dict[str, Any]]) -> bool:
    """Return True if a trajectory invokes OpenCode's `question` tool (not in Plan read-only palette)."""
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict) and str(fn.get("name") or "").strip().lower() == "question":
                return True
        if str(m.get("name") or "").strip().lower() == "question":
            return True
        text = str(m.get("content") or "")
        if "<function=question>" in text or '"name": "question"' in text or '"name":"question"' in text:
            return True
    return False


def _matches_slice(rec: dict[str, Any], slice_name: str, subset: str) -> bool:
    cat = str(rec.get("question_category") or "").strip().lower()
    if slice_name == "opencode_plan":
        return cat in PLAN_CATEGORIES or subset in PLAN_SUBSETS
    if slice_name == "opencode_build":
        return cat not in PLAN_CATEGORIES
    if slice_name == "all":
        return True
    raise ValueError(f"Unsupported slice_name: {slice_name!r} (expected 'opencode_build', 'opencode_plan', or 'all')")


def iter_local_jsonl(paths: Iterable[Path], *, subset: str = "local") -> Iterator[tuple[str, dict[str, Any]]]:
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            yield subset, json.loads(line)


def iter_hf_streaming(
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    subsets: tuple[str, ...] = DEFAULT_SUBSETS,
) -> Iterator[tuple[str, dict[str, Any]]]:
    from datasets import load_dataset  # type: ignore[import-untyped]

    for subset in subsets:
        ds = load_dataset(dataset_id, subset, split="train", streaming=True)
        for row in ds:
            yield subset, dict(row)


def export_opencode_slice(
    records: Iterable[tuple[str, dict[str, Any]]],
    *,
    slice_name: str,
    train_out: Path,
    holdout_out: Path,
    max_train: int = 2000,
    max_holdout: int = 500,
    holdout_fraction: float = 0.005,
    max_chars: int = 24000,
    salt: str = "blood-bench-opencode-v1",
    exclude_question_tool: bool | None = None,
) -> SliceSummary:
    """Stream records into strictly disjoint `train_out` and `holdout_out` JSONL files."""
    drop_question = (slice_name == "opencode_plan") if exclude_question_tool is None else exclude_question_tool
    train_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    skipped_contam = 0
    skipped_filter = 0

    for subset, rec in records:
        if len(train_rows) >= max_train and len(holdout_rows) >= max_holdout:
            break
        uid = _record_uid(rec)
        if uid in seen_uids:
            continue
        seen_uids.add(uid)

        if not _matches_slice(rec, slice_name, subset):
            skipped_filter += 1
            continue
        messages = _extract_messages(rec)
        if len(messages) < 2 or not any(m["role"] == "assistant" for m in messages):
            skipped_filter += 1
            continue
        if drop_question and _uses_question_tool(messages):
            skipped_filter += 1
            continue
        total_chars = sum(len(str(m.get("content") or "")) for m in messages)
        if max_chars > 0 and total_chars > max_chars:
            skipped_filter += 1
            continue
        if _has_blood_contamination(messages):
            skipped_contam += 1
            continue

        in_holdout = is_holdout_uuid(uid, salt=salt, holdout_fraction=holdout_fraction)
        normalized = {
            "uuid": uid,
            "split": "holdout" if in_holdout else "train",
            "slice": slice_name,
            "subset": subset,
            "question_category": str(rec.get("question_category") or ""),
            "complexity_level": str(rec.get("complexity_level") or ""),
            "messages": messages,
        }
        if in_holdout:
            if len(holdout_rows) < max_holdout:
                holdout_rows.append(normalized)
        else:
            if len(train_rows) < max_train:
                train_rows.append(normalized)

    train_out.parent.mkdir(parents=True, exist_ok=True)
    holdout_out.parent.mkdir(parents=True, exist_ok=True)
    train_out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows),
        encoding="utf-8",
    )
    holdout_out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in holdout_rows),
        encoding="utf-8",
    )
    return SliceSummary(
        slice_name=slice_name,
        train_count=len(train_rows),
        holdout_count=len(holdout_rows),
        skipped_blood_contamination=skipped_contam,
        skipped_filter=skipped_filter,
        train_path=train_out,
        holdout_path=holdout_out,
        train_sha256=hashlib.sha256(train_out.read_bytes()).hexdigest(),
        holdout_sha256=hashlib.sha256(holdout_out.read_bytes()).hexdigest(),
    )
