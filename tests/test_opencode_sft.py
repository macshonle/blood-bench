"""Offline unit tests for blood_bench.opencode_sft (deterministic UUID-hash holdout & contamination filter)."""

from __future__ import annotations

import json
from pathlib import Path

from blood_bench.opencode_sft import (
    export_opencode_slice,
    is_holdout_uuid,
    iter_local_jsonl,
)


def _make_row(uid: str, *, category: str = "code_generation", body: str = "Fix main.py") -> dict[str, object]:
    return {
        "uuid": uid,
        "question_category": category,
        "complexity_level": "intermediate",
        "messages": [
            {"role": "user", "content": body},
            {"role": "assistant", "content": "Edited main.py and ran pytest."},
        ],
    }


def test_uuid_holdout_is_deterministic_and_disjoint(tmp_path: Path) -> None:
    src = tmp_path / "opencode_sample.jsonl"
    rows = [_make_row(f"uid-{i:04d}") for i in range(60)]
    # Add two Blood-contaminated rows that must be rejected.
    rows.append(_make_row("uid-blood-1", body="Run blood check on main.blood"))
    rows.append(_make_row("uid-blood-2", body="Inspect blood-bench catalog"))
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Use holdout_fraction=0.25 on 60 items so both train and holdout are populated deterministically.
    summary1 = export_opencode_slice(
        iter_local_jsonl([src], subset="general"),
        slice_name="opencode_build",
        train_out=tmp_path / "train1.jsonl",
        holdout_out=tmp_path / "holdout1.jsonl",
        max_train=100,
        max_holdout=100,
        holdout_fraction=0.25,
    )
    summary2 = export_opencode_slice(
        iter_local_jsonl([src], subset="general"),
        slice_name="opencode_build",
        train_out=tmp_path / "train2.jsonl",
        holdout_out=tmp_path / "holdout2.jsonl",
        max_train=100,
        max_holdout=100,
        holdout_fraction=0.25,
    )

    assert summary1.skipped_blood_contamination == 2
    assert summary1.train_count > 0
    assert summary1.holdout_count > 0
    assert summary1.train_count + summary1.holdout_count == 60
    assert summary1.train_sha256 == summary2.train_sha256
    assert summary1.holdout_sha256 == summary2.holdout_sha256

    train_uids = {json.loads(ln)["uuid"] for ln in summary1.train_path.read_text(encoding="utf-8").splitlines()}
    holdout_uids = {json.loads(ln)["uuid"] for ln in summary1.holdout_path.read_text(encoding="utf-8").splitlines()}
    assert train_uids.isdisjoint(holdout_uids)
    assert all(is_holdout_uuid(u, holdout_fraction=0.25) for u in holdout_uids)
    assert all(not is_holdout_uuid(u, holdout_fraction=0.25) for u in train_uids)


def test_opencode_plan_vs_build_slice_filtering(tmp_path: Path) -> None:
    src = tmp_path / "mixed.jsonl"
    rows = [
        _make_row("p1", category="planning_and_task_structuring", body="Design an API migration plan"),
        _make_row("p2", category="architecture_and_design", body="Scope module boundaries"),
        _make_row("b1", category="code_generation", body="Implement LRU cache in Rust"),
        _make_row("b2", category="debugging", body="Fix off-by-one in parser.py"),
    ]
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    plan_res = export_opencode_slice(
        iter_local_jsonl([src], subset="general"),
        slice_name="opencode_plan",
        train_out=tmp_path / "plan_tr.jsonl",
        holdout_out=tmp_path / "plan_ho.jsonl",
        holdout_fraction=0.001,
    )
    build_res = export_opencode_slice(
        iter_local_jsonl([src], subset="general"),
        slice_name="opencode_build",
        train_out=tmp_path / "build_tr.jsonl",
        holdout_out=tmp_path / "build_ho.jsonl",
        holdout_fraction=0.001,
    )

    assert plan_res.train_count + plan_res.holdout_count == 2
    assert build_res.train_count + build_res.holdout_count == 2


def test_opencode_plan_excludes_question_tool_by_default(tmp_path: Path) -> None:
    src = tmp_path / "plan_q.jsonl"
    rows = [
        _make_row("p-clean", category="planning_and_task_structuring", body="Plan refactor"),
        {
            "uuid": "p-question",
            "question_category": "planning_and_task_structuring",
            "complexity_level": "intermediate",
            "messages": [
                {"role": "user", "content": "Plan refactor"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "question", "arguments": "{}"}}
                    ],
                },
            ],
        },
    ]
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    plan_res = export_opencode_slice(
        iter_local_jsonl([src], subset="general"),
        slice_name="opencode_plan",
        train_out=tmp_path / "plan_q_tr.jsonl",
        holdout_out=tmp_path / "plan_q_ho.jsonl",
        holdout_fraction=0.001,
    )
    assert plan_res.train_count + plan_res.holdout_count == 1
