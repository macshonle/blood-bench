"""Unit and end-to-end handler tests for blood_bench.dory_server (native Dory 2.0 tool calling)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from blood_bench.catalog import get_tasks
from blood_bench.dory_server import (
    BaseDoryBackend,
    ChatRequest,
    handle_chat_completion,
    load_safetensors_f32,
    parse_adapter_spec,
    parse_dory_tool_calls,
    render_dory_chat,
)
from blood_bench.opencode import (
    OPENCODE_TOOLS,
    ModelTurn,
    evaluate_task_opencode,
)
from blood_bench.schema import ContextMode, GradeResult, Split, Task


def test_render_dory_chat_with_tools_and_grouped_tool_responses() -> None:
    messages = [
        {"role": "system", "content": "You are a Blood assistant."},
        {"role": "user", "content": "Inspect and edit main.blood."},
        {
            "role": "assistant",
            "content": "<think>\nOld reasoning that should be truncated.\n</think>Reading files.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": json.dumps({"path": "main.blood", "offset": 1, "limit": 20}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "read", "content": "1: namespace bench_task"},
        {"role": "tool", "tool_call_id": "call_2", "name": "glob", "content": "main.blood\ntests.blood"},
        {"role": "user", "content": "Now finish the edit."},
    ]
    rendered = render_dory_chat(messages, tools=OPENCODE_TOOLS, enable_thinking=False)

    assert "# Tools" in rendered
    assert "<function>\n<name>edit</name>" in rendered
    assert "<parameter=path>\nmain.blood\n</parameter>" in rendered
    assert "Old reasoning that should be truncated." not in rendered
    assert "<|im_start|>user\n<tool_response>\n1: namespace bench_task\n</tool_response>\n<tool_response>\nmain.blood\ntests.blood\n</tool_response>\n<|im_end|>\n" in rendered
    assert rendered.endswith("<|im_start|>assistant\n<think></think>")


def test_parse_dory_tool_calls_multiline_and_coercion() -> None:
    raw = (
        "<think>\nNeed to inspect line 10 and patch main.blood.\n</think>\n"
        "Inspecting and patching.\n"
        "<tool_call>\n"
        "<function=read>\n"
        "<parameter=path>\nmain.blood\n</parameter>\n"
        "<parameter=offset>\n10\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=edit>\n"
        "<parameter=path>\nmain.blood\n</parameter>\n"
        "<parameter=oldString>\nlet x = 1\nlet y = 2\n</parameter>\n"
        "<parameter=newString>\nlet x: i64 = 1\nlet y: i64 = 2\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    content, calls, reasoning = parse_dory_tool_calls(raw, tools=OPENCODE_TOOLS)
    assert reasoning == "Need to inspect line 10 and patch main.blood."
    assert content == "Inspecting and patching."
    assert len(calls) == 2

    read_args = json.loads(calls[0]["function"]["arguments"])
    assert read_args == {"path": "main.blood", "offset": 10}
    assert isinstance(read_args["offset"], int)

    edit_args = json.loads(calls[1]["function"]["arguments"])
    assert edit_args["path"] == "main.blood"
    assert edit_args["oldString"] == "let x = 1\nlet y = 2"
    assert edit_args["newString"] == "let x: i64 = 1\nlet y: i64 = 2"


def test_parse_adapter_spec_and_safetensors_loader(tmp_path: Path) -> None:
    assert parse_adapter_spec("o_blood=s_offset:adapters/o.safetensors") == (
        "o_blood",
        "s_offset",
        Path("adapters/o.safetensors"),
    )
    assert parse_adapter_spec("o_default=adapters/o.safetensors") == (
        "o_default",
        "s_offset",
        Path("adapters/o.safetensors"),
    )
    assert parse_adapter_spec("s0_blood=s0:adapters/s0.safetensors") == (
        "s0_blood",
        "s0",
        Path("adapters/s0.safetensors"),
    )

    payload = struct.pack("<2f", 1.5, -2.25)
    header = json.dumps({"p15": {"dtype": "F32", "shape": [2], "data_offsets": [0, len(payload)]}}).encode("utf-8")
    st_path = tmp_path / "tiny.safetensors"
    st_path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    loaded = load_safetensors_f32(st_path)
    assert loaded["p15"][0] == (2,)
    assert struct.unpack("<2f", loaded["p15"][1]) == pytest.approx((1.5, -2.25))


class _ScriptedDoryBackend(BaseDoryBackend):
    def __init__(self, responses: list[str]) -> None:
        self.adapters = ("o_blood",)
        self._responses = iter(responses)
        self.seen_prompts: list[str] = []

    def generate(self, req: ChatRequest) -> tuple[str, int, int, str]:
        self.seen_prompts.append(req.prompt)
        return next(self._responses), 120, 40, "stop"


def test_dory_server_handler_end_to_end_with_opencode_harness() -> None:
    task = get_tasks(split=Split.EVAL)[0]
    backend = _ScriptedDoryBackend(
        [
            (
                "<tool_call>\n<function=read>\n<parameter=path>\nmain.blood\n</parameter>\n"
                "</function>\n</tool_call>"
            ),
            (
                "<tool_call>\n<function=edit>\n<parameter=path>\nmain.blood\n</parameter>\n"
                "<parameter=oldString>\n// Implement the required public interface below in Blood v0.0.28.\n</parameter>\n"
                "<parameter=newString>\n// SOLVED BY DORY\n</parameter>\n"
                "</function>\n</tool_call>"
            ),
            "Done — verified main.blood.",
        ]
    )

    def turn_fn(messages, tools) -> ModelTurn:
        status, resp = handle_chat_completion(
            {
                "model": "dory-k4:o_blood",
                "messages": messages,
                "tools": tools,
                "temperature": 0.0,
                "max_tokens": 256,
                "seed": 421,
            },
            backend,
        )
        assert status == 200
        choice = resp["choices"][0]
        msg = choice["message"]
        if msg.get("tool_calls"):
            assert choice["finish_reason"] == "tool_calls"
        return ModelTurn(content=msg.get("content") or "", tool_calls=msg.get("tool_calls") or [], wall_ms=5)

    def fake_grade(t: Task, code: str) -> GradeResult:
        if "// SOLVED BY DORY" in code:
            return GradeResult(t.id, True, True, True, "", 5)
        return GradeResult(t.id, False, False, False, "not solved", 5)

    run = evaluate_task_opencode(
        task,
        mode=ContextMode.TINY_ANCHOR,
        model="dory-k4:o_blood",
        turn_fn=turn_fn,
        skill_text="# Blood Skill",
        max_turns=5,
        grade_fn=fake_grade,
    )
    assert run.passed is True
    assert run.harness == "opencode"
    assert run.tool_turns == 3
    assert run.edit_calls == 1
    assert run.edit_successes == 1
    assert run.edit_success_rate == pytest.approx(1.0)
    assert run.skill_loaded is False
    assert "<tool_response>" in backend.seen_prompts[1]
    assert "<function=edit>" in backend.seen_prompts[2]


def test_parse_dory_tool_calls_thinking_mode_only_closing_tag() -> None:
    # Prompt already ends with "<think>\n", so model output has reasoning then "</think>".
    raw = (
        "Draft:\n```blood\nfn wrong() -> i64 { 0 }\n```\n</think>\n"
        "```blood\nfn right() -> i64 { 42 }\n```"
    )
    content, calls, reasoning = parse_dory_tool_calls(raw, tools=None, thinking=True)
    assert "fn wrong()" in reasoning
    assert "fn wrong()" not in content
    assert "fn right()" in content
    assert calls == []


def test_parse_dory_tool_calls_thinking_mode_unclosed_truncation() -> None:
    # Model hit max_tokens inside <think> without emitting </think>.
    raw = "Still thinking about draft:\n```blood\nfn draft() -> i64 { 1 }\n```"
    content, calls, reasoning = parse_dory_tool_calls(raw, tools=None, thinking=True)
    assert content == ""
    assert calls == []
    assert "fn draft()" in reasoning


def test_torch_dory_backend_fails_closed_on_missing_or_unimplemented_adapters(tmp_path: Path) -> None:
    from blood_bench.dory_server import TorchDoryBackend

    missing = tmp_path / "does_not_exist.safetensors"
    with pytest.raises(FileNotFoundError):
        TorchDoryBackend(str(tmp_path), s_offset_path=missing)

    real_file = tmp_path / "adapter.safetensors"
    real_file.write_bytes(b"")
    with pytest.raises(NotImplementedError):
        TorchDoryBackend(str(tmp_path), s_offset_path=real_file)
    with pytest.raises(NotImplementedError):
        TorchDoryBackend(str(tmp_path), s0_path=real_file)
    with pytest.raises(NotImplementedError):
        TorchDoryBackend(str(tmp_path), adapters=(("o_blood", "s_offset", real_file),))
