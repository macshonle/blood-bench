"""Unit tests for blood-bench catalog, prompt modes, repair loop, and distillation export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from blood_bench.catalog import TASKS, TINY_ANCHOR, check_train_eval_overlap, get_tasks, heldout_family_ids
from blood_bench.opencode import (
    ModelTurn,
    OpenCodeWorkspace,
    evaluate_task_opencode,
    parse_fallback_tool_calls,
)
from blood_bench.runner import (
    ANTI_RUST_REPAIRS,
    build_messages,
    evaluate_task,
    export_distill_pack,
    extract_blood_code,
    parse_blood_cmd,
)
from blood_bench.schema import ContextMode, GradeResult, Split, Task


def test_task_ids_are_unique() -> None:
    ids = [t.id for t in TASKS]
    assert len(ids) == len(set(ids))


def test_train_and_eval_have_zero_8gram_overlap() -> None:
    assert check_train_eval_overlap(ngram=8) == []


def test_tiny_anchor_stays_compact() -> None:
    # Keep the discrete KV anchor concise (< 65 whitespace-separated words).
    assert len(TINY_ANCHOR.split()) < 65


def test_build_messages_context_modes() -> None:
    task = get_tasks(split=Split.EVAL)[0]

    with pytest.raises(ValueError, match="skill_text"):
        build_messages(task, ContextMode.FULL_SKILL)

    m_full = build_messages(task, ContextMode.FULL_SKILL, skill_text="# Blood Skill")
    assert "# Blood Skill" in m_full[0]["content"]

    m_tiny = build_messages(task, ContextMode.TINY_ANCHOR)
    assert m_tiny[0]["content"] == TINY_ANCHOR

    m_bare = build_messages(task, ContextMode.NO_ANCHOR)
    assert "Blood v0.0.28" not in m_bare[0]["content"]

    m_repair = build_messages(
        task,
        ContextMode.TINY_ANCHOR,
        prior_code="fn bad() {}",
        prior_diagnostic="error: missing return",
    )
    assert len(m_repair) == 4
    assert "missing return" in m_repair[-1]["content"]


def test_extract_blood_code() -> None:
    raw = "Here is the code:\n```blood\ntype Month = u8 where self >= 1 && self <= 12\n```\n"
    assert extract_blood_code(raw) == "type Month = u8 where self >= 1 && self <= 12"


def test_parse_blood_cmd_supports_wsl() -> None:
    assert parse_blood_cmd("blood") == ("blood",)
    assert parse_blood_cmd("wsl blood") == ("wsl", "blood")


def test_evaluate_task_repair_loop() -> None:
    task = get_tasks(split=Split.EVAL)[0]
    replies = iter(["```blood\nbad_code\n```", "```blood\ngood_code\n```"])

    def fake_complete(messages: list[dict[str, str]]) -> str:
        return next(replies)

    def fake_grade(t: Task, code: str) -> GradeResult:
        if code == "good_code":
            return GradeResult(t.id, True, True, True, "", 10)
        return GradeResult(t.id, False, False, False, "syntax error", 10)

    run = evaluate_task(
        task,
        mode=ContextMode.TINY_ANCHOR,
        model="mock-dory",
        complete_fn=fake_complete,
        max_repairs=2,
        grade_fn=fake_grade,
    )
    assert run.passed is True
    assert len(run.attempts) == 2
    assert run.attempts[0].grade.passed is False
    assert run.attempts[1].grade.passed is True


def test_export_distill_pack_excludes_eval(tmp_path: Path) -> None:
    skill = tmp_path / "SKILL.md"
    skill.write_text("# Blood v0.0.28 Skill\n", encoding="utf-8")
    ex_dir = tmp_path / "examples"
    ex_dir.mkdir()
    (ex_dir / "sample.blood").write_text("namespace sample\npub fn one() -> u64 { 1 }\n", encoding="utf-8")
    out = tmp_path / "distill.jsonl"

    count = export_distill_pack(out, skill_path=skill, examples_dir=ex_dir)
    train_ids = {t.id for t in get_tasks(split=Split.TRAIN) if t.family_id not in heldout_family_ids()}
    eval_ids = {t.id for t in get_tasks(split=Split.EVAL)}
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert count == len(rows)

    task_rows = [r for r in rows if r["kind"] == "train_task"]
    repair_rows = [r for r in rows if r["kind"] == "anti_rust_repair"]
    example_rows = [r for r in rows if r["kind"] == "example_program"]
    assert {r["id"] for r in task_rows} == train_ids
    assert {r["family_id"] for r in rows}.isdisjoint(heldout_family_ids())
    assert len(repair_rows) == len(ANTI_RUST_REPAIRS)
    assert len(example_rows) == 1
    assert {r["id"] for r in rows}.isdisjoint(eval_ids)
    assert all("```blood" in r["target_completion"] for r in rows)


def test_export_distill_pack_masked_repair_log_and_eval_guard(tmp_path: Path) -> None:
    skill = tmp_path / "SKILL.md"
    skill.write_text("# Blood v0.0.28 Skill\n", encoding="utf-8")
    train_task = get_tasks(split=Split.TRAIN)[0]
    eval_task = get_tasks(split=Split.EVAL)[0]

    train_log = tmp_path / "train_rollout.jsonl"
    train_log.write_text(
        json.dumps(
            {
                "task_id": train_task.id,
                "split": Split.TRAIN.value,
                "family": train_task.family.value,
                "context_mode": ContextMode.TINY_ANCHOR.value,
                "model": "dory-k4",
                "passed": False,
                "attempts": [
                    {
                        "attempt": 1,
                        "extracted_code": "namespace bench_task\n// broken draft",
                        "grade": {
                            "check_ok": False,
                            "test_ok": False,
                            "negative_rejects_ok": False,
                            "diagnostic": "[check] error: refinement failed",
                        },
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out = tmp_path / "distill_with_repairs.jsonl"
    export_distill_pack(out, skill_path=skill, repair_logs=(train_log,), include_repairs=False)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    cr_rows = [r for r in rows if r["kind"] == "compiler_repair"]
    assert len(cr_rows) == 1
    rec = cr_rows[0]
    assert rec["mask_prior_assistant_turns"] is True
    assert len(rec["student_messages"]) == 4
    assert rec["student_messages"][2]["role"] == "assistant"
    assert "broken draft" in rec["student_messages"][2]["content"]
    assert "[check] error: refinement failed" in rec["student_messages"][3]["content"]
    assert train_task.reference_solution.strip() in rec["target_completion"]

    bad_log = tmp_path / "eval_leak.jsonl"
    bad_log.write_text(
        json.dumps({"task_id": eval_task.id, "split": Split.EVAL.value, "attempts": []}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="held-out task"):
        export_distill_pack(out, skill_path=skill, repair_logs=(bad_log,))

    confirm_task = get_tasks(split=Split.CONFIRM)[0]
    bad_confirm = tmp_path / "confirm_leak.jsonl"
    bad_confirm.write_text(
        json.dumps({"task_id": confirm_task.id, "split": Split.CONFIRM.value, "attempts": []}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="held-out task"):
        export_distill_pack(out, skill_path=skill, repair_logs=(bad_confirm,))


def test_opencode_workspace_tools_and_protections(tmp_path: Path) -> None:
    task = get_tasks(split=Split.EVAL)[0]
    ws = OpenCodeWorkspace(tmp_path, task=task, skill_text="# Blood v0.0.28 Skill")

    ok_glob, files = ws.dispatch("glob", {"pattern": "*.blood"})
    assert ok_glob and "main.blood" in files and "tests.blood" in files

    ok_read, text = ws.dispatch("read", {"path": "main.blood", "offset": 1, "limit": 5})
    assert ok_read and text.startswith("1: // Implement")

    ok_grep, hits = ws.dispatch("grep", {"pattern": "namespace bench_task"})
    assert ok_grep and "main.blood:" in hits

    # Path traversal and protected test file writes must fail.
    ok_esc, msg_esc = ws.dispatch("read", {"path": "../outside.txt"})
    assert not ok_esc and "escapes" in msg_esc
    ok_prot, msg_prot = ws.dispatch("write", {"path": "tests.blood", "content": "// hack"})
    assert not ok_prot and "read-only" in msg_prot

    # Edit tracking: 1 missing + 1 ambiguous + 1 unique match => 1/3.
    ws.dispatch("write", {"path": "main.blood", "content": "alpha\nalpha\nbeta\n"})
    ok_e1, _ = ws.dispatch("edit", {"path": "main.blood", "oldString": "missing", "newString": "x"})
    ok_e2, _ = ws.dispatch("edit", {"path": "main.blood", "oldString": "alpha", "newString": "x"})
    ok_e3, _ = ws.dispatch("edit", {"path": "main.blood", "oldString": "beta", "newString": "gamma"})
    assert (ok_e1, ok_e2, ok_e3) == (False, False, True)
    assert ws.edit_calls == 3 and ws.edit_successes == 1
    assert ws.edit_success_rate == pytest.approx(1 / 3)
    assert "gamma" in ws.read_main_code()

    # On-demand skill loading.
    assert ws.skill_loaded is False
    ok_sk, sk_body = ws.dispatch("skill", {"name": "blood"})
    assert ok_sk and "Blood v0.0.28 Skill" in sk_body and ws.skill_loaded is True


def test_parse_fallback_tool_calls() -> None:
    raw = (
        'Let me inspect the file.\n'
        '<tool_call>{"name": "read", "arguments": {"path": "main.blood"}}</tool_call>'
    )
    calls = parse_fallback_tool_calls(raw)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "read"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "main.blood"}


def test_evaluate_task_opencode_loop() -> None:
    task = get_tasks(split=Split.EVAL)[0]
    turns = iter(
        [
            ModelTurn(
                content="",
                tool_calls=[
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "main.blood"}'}},
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "edit",
                            "arguments": json.dumps({"path": "main.blood", "oldString": "NOT_HERE", "newString": "x"}),
                        },
                    },
                ],
                wall_ms=15,
            ),
            ModelTurn(
                content="",
                tool_calls=[
                    {"id": "c3", "type": "function", "function": {"name": "skill", "arguments": '{"name": "blood"}'}},
                    {
                        "id": "c4",
                        "type": "function",
                        "function": {
                            "name": "edit",
                            "arguments": json.dumps(
                                {
                                    "path": "main.blood",
                                    "oldString": "// Implement the required public interface below in Blood v0.0.28.",
                                    "newString": "// SOLVED",
                                }
                            ),
                        },
                    },
                ],
                wall_ms=20,
            ),
            ModelTurn(content="All tests pass.", tool_calls=[], wall_ms=5),
        ]
    )

    def fake_turn(messages, tools):
        return next(turns)

    def fake_grade(t: Task, code: str) -> GradeResult:
        if "// SOLVED" in code:
            return GradeResult(t.id, True, True, True, "", 12)
        return GradeResult(t.id, False, False, False, "not solved", 12)

    run = evaluate_task_opencode(
        task,
        mode=ContextMode.TINY_ANCHOR,
        model="mock-dory",
        turn_fn=fake_turn,
        skill_text="# Blood Skill",
        max_turns=6,
        grade_fn=fake_grade,
    )
    assert run.harness == "opencode"
    assert run.passed is True
    assert run.tool_turns == 3
    assert run.edit_calls == 2
    assert run.edit_successes == 1
    assert run.edit_success_rate == pytest.approx(0.5)
    assert run.skill_loaded is True
    assert len(run.tool_trace) == 4
    assert run.attempts[0].wall_ms == 40


def test_opencode_tool_output_truncation_and_read_pagination(tmp_path: Path) -> None:
    task = get_tasks(split=Split.EVAL)[0]
    ws = OpenCodeWorkspace(
        tmp_path,
        task=task,
        max_output_lines=20,
        max_output_bytes=1024,
    )

    # Oversized shell output preserves the tail and saves the full output under .opencode/tool-output/.
    ok_sh, out_sh = ws.dispatch(
        "shell",
        {"command": "python3 -c 'for i in range(1, 80): print(f\"line-{i:03d}-payload\")'"},
    )
    assert ok_sh
    assert "truncated; full output saved to `.opencode/tool-output/tool_0001.txt`" in out_sh
    assert "line-079-payload" in out_sh
    assert "line-001-payload" not in out_sh

    # Saved tool output is readable via `read` (and paginated with next offset hint).
    ok_rd, out_rd = ws.dispatch("read", {"path": ".opencode/tool-output/tool_0001.txt", "offset": 1, "limit": 5})
    assert ok_rd
    assert "line-001-payload" in out_rd
    assert "use offset=6 to read more" in out_rd

    # Glob caps at OPENCODE_GLOB_LIMIT (100) under default OpenCode output limits.
    ws_default = OpenCodeWorkspace(tmp_path, task=task)
    for i in range(105):
        (tmp_path / f"f_{i:03d}.txt").write_text("x", encoding="utf-8")
    ok_gl, out_gl = ws_default.dispatch("glob", {"pattern": "*.txt"})
    assert ok_gl and "truncated to 100 of 105 matches" in out_gl


def test_export_distill_source_dir_chunking_and_opencode_style(tmp_path: Path) -> None:
    from blood_bench.runner import _chunk_blood_source

    skill = tmp_path / "SKILL.md"
    skill.write_text("# Blood v0.0.28 Skill\n", encoding="utf-8")
    src_dir = tmp_path / "blood_src"
    (src_dir / "nested").mkdir(parents=True)
    big_blood = (
        "namespace ryu_demo\n\n"
        + "\n\n".join(
            f"pub fn step_{i}(x: u64) -> u64 {{\n    let acc: u64 = x + {i}\n    acc * 2\n}}"
            for i in range(8)
        )
        + "\n"
    )
    (src_dir / "nested" / "ryu_float.blood").write_text(big_blood, encoding="utf-8")
    # Hidden/store directories must be skipped.
    (src_dir / ".blood_store").mkdir()
    (src_dir / ".blood_store" / "ignored.blood").write_text("pub fn skip() -> u64 { 0 }\n", encoding="utf-8")

    chunks = _chunk_blood_source(big_blood, max_chunk_chars=260)
    assert len(chunks) >= 2
    assert all("namespace ryu_demo" in c for c in chunks)

    out = tmp_path / "distill_src.jsonl"
    export_distill_pack(
        out,
        skill_path=skill,
        source_dirs=(src_dir,),
        max_chunk_chars=260,
        include_repairs=False,
        include_opencode_style=True,
    )
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    src_rows = [r for r in rows if r["kind"] == "source_chunk"]
    oc_rows = [r for r in rows if r["kind"] == "opencode_source_edit"]
    assert len(src_rows) == len(chunks)
    assert len(oc_rows) == len(chunks)
    assert all("ignored.blood" not in str(r.get("source_file", "")) for r in src_rows)
    assert all(r["mask_prior_assistant_turns"] is True for r in oc_rows)
    assert all("<function=edit>" in r["target_completion"] for r in oc_rows)
    assert all("<parameter=oldString>" in r["target_completion"] for r in oc_rows)
    assert all("<parameter=newString>" in r["target_completion"] for r in oc_rows)
    assert all("// TODO: implement" in r["student_messages"][-1]["content"] for r in oc_rows)
