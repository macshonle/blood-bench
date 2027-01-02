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


def test_torch_dory_backend_fails_closed_on_missing_adapter(tmp_path: Path) -> None:
    from blood_bench.dory_server import TorchDoryBackend

    missing = tmp_path / "does_not_exist.safetensors"
    with pytest.raises(FileNotFoundError):
        TorchDoryBackend(str(tmp_path), s_offset_path=missing)
    with pytest.raises(FileNotFoundError):
        TorchDoryBackend(str(tmp_path), s0_path=missing)
    with pytest.raises(FileNotFoundError):
        TorchDoryBackend(str(tmp_path), adapters=(("o_blood", "s_offset", missing),))


def test_dory_torch_cached_decode_and_adapters(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from blood_bench.dory_server import TorchDoryBackend
    from blood_bench.dory_torch import DORY_GDP_SITES, DoryTorchModel

    model = DoryTorchModel.tiny(seed=7)
    ids = torch.tensor([[3, 11, 25, 7, 19, 42]], dtype=torch.long)

    # 1. Verify cached prefill + token-by-token decode matches full-sequence forward for k=2 and k=4.
    for k in (2, 4):
        model.set_loops(k)
        with torch.inference_mode():
            full_logits = model(ids, passes=k)
            cache = model.make_cache()
            prefill_logits = model(ids[:, :4], passes=k, cache=cache)
            step1 = model(ids[:, 4:5], passes=k, cache=cache)
            step2 = model(ids[:, 5:6], passes=k, cache=cache)
            cached_logits = torch.cat((prefill_logits, step1, step2), dim=1)
        assert torch.allclose(full_logits, cached_logits, atol=1e-4, rtol=1e-4)

    # 2. Verify S0 and s_offset adapters load from safetensors and serve cleanly.
    def _write_adapter(path: Path, val: float) -> None:
        header_obj: dict[str, object] = {}
        blobs = bytearray()
        shape = [4, 4, 4]
        count = 4 * 4 * 4
        raw = struct.pack(f"<{count}f", *([val] * count))
        for site in DORY_GDP_SITES:
            start = len(blobs)
            blobs.extend(raw)
            header_obj[f"p{site}"] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(blobs)]}
        header_bytes = json.dumps(header_obj).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(blobs))

    s0_file = tmp_path / "s0.safetensors"
    off_file = tmp_path / "offset.safetensors"
    _write_adapter(s0_file, 0.25)
    _write_adapter(off_file, -0.35)

    class _DummyTok:
        eos_ids = {0}

        def encode(self, text: str) -> list[int]:
            return [3, 11, 25, 7]

        def decode(self, tids: list[int]) -> str:
            return " ".join(str(t) for t in tids)

    backend = TorchDoryBackend(
        str(tmp_path),
        adapters=(("s0_blood", "s0", s0_file), ("o_blood", "s_offset", off_file)),
        device="cpu",
        model=model,
        tokenizer=_DummyTok(),
    )
    assert backend.adapters == ("s0_blood", "o_blood")

    for model_name in ("dory-k2", "dory-k4", "dory-k4:s0_blood", "dory-k4:o_blood"):
        status, resp = handle_chat_completion(
            {
                "model": model_name,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
                "temperature": 0.0,
            },
            backend,
        )
        assert status == 200
        assert resp["usage"]["completion_tokens"] <= 3


def test_dory_torch_fla_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("fla")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for fla Triton chunk_gated_delta_rule kernel")

    from blood_bench.dory_torch import DORY_GDP_SITES, DoryConfig, DoryTorchModel, _GDPCache

    # Use realistic GDP head dimensions (dk=64, dv=32) so Triton tile sizes are exercised.
    cfg = DoryConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=32,
        loop_conditioning_hidden_size=16,
        loop_adapter_rank=8,
    )
    torch.manual_seed(11)
    model = DoryTorchModel(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 17), device="cuda", dtype=torch.long)

    s0 = {f"p{site}": torch.randn(4, 32, 64, device="cuda", dtype=torch.float32) * 0.05 for site in DORY_GDP_SITES}
    s_offset = {
        f"p{site}": torch.randn(4, 32, 64, device="cuda", dtype=torch.float32) * 0.05 for site in DORY_GDP_SITES
    }

    for k in (2, 4):
        model.set_loops(k)
        with torch.inference_mode():
            monkeypatch.setenv("BLOOD_BENCH_DISABLE_FLA", "1")
            ref_cache = model.make_cache(s0=s0)
            ref_logits = model(ids, passes=k, cache=ref_cache, s_offset=s_offset)

            monkeypatch.delenv("BLOOD_BENCH_DISABLE_FLA", raising=False)
            fla_cache = model.make_cache(s0=s0)
            fla_logits = model(ids, passes=k, cache=fla_cache, s_offset=s_offset)

        assert torch.allclose(ref_logits.float(), fla_logits.float(), atol=5e-2, rtol=2e-2)
        for key, ref_slot in ref_cache.slots.items():
            if isinstance(ref_slot, _GDPCache) and ref_slot.state is not None:
                fla_slot = fla_cache.slots[key]
                assert isinstance(fla_slot, _GDPCache) and fla_slot.state is not None
                assert torch.allclose(ref_slot.state, fla_slot.state, atol=5e-2, rtol=2e-2)


def test_mlx_dory_backend_fails_closed_on_missing_adapter(tmp_path: Path) -> None:
    from blood_bench.dory_server import MLXDoryBackend

    missing = tmp_path / "missing.safetensors"
    with pytest.raises(FileNotFoundError):
        MLXDoryBackend(tmp_path, s0_path=missing)
    with pytest.raises(FileNotFoundError):
        MLXDoryBackend(tmp_path, lora_path=missing)
    with pytest.raises(FileNotFoundError):
        MLXDoryBackend(tmp_path, adapters=(("joint", "composite", Path(f"s0:{missing}+lora:{missing}")),))


def test_mlx_dory_backend_loads_lora_bundle_and_composite_and_restores(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from types import SimpleNamespace
    from blood_bench.dory_server import DORY_GDP_SITES, MLXDoryBackend

    def _write_st(path: Path, tensors: dict[str, tuple[list[int], list[float]]], meta: dict[str, str]) -> None:
        header_obj: dict[str, object] = {"__metadata__": meta}
        blobs = bytearray()
        for name, (shape, vals) in tensors.items():
            raw = struct.pack(f"<{len(vals)}f", *vals)
            start = len(blobs)
            blobs.extend(raw)
            header_obj[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(blobs)]}
        hb = json.dumps(header_obj).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(blobs))

    class _Linear:
        def __init__(self, out_d: int, in_d: int) -> None:
            self.weight = mx.zeros((out_d, in_d), dtype=mx.float32)

        def __call__(self, x):
            return x @ self.weight.T

    layers = [SimpleNamespace(mixer=SimpleNamespace(up_proj=_Linear(8, 4))) for _ in range(16)]
    fake_model = SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=mx.zeros((16, 4), dtype=mx.bfloat16)),
            layers=layers,
        )
    )
    fake_tok = SimpleNamespace(eos_token_ids=[0], eos_token_id=0)

    s0_tensors = {f"p{s}": ([2, 2, 2], [0.1] * 8) for s in DORY_GDP_SITES}
    lora_tensors = {
        "layers.15.mixer.up_proj.lora_A": ([2, 4], [0.5] * 8),
        "layers.15.mixer.up_proj.lora_B": ([8, 2], [0.25] * 16),
    }
    bundle_tensors = {f"s0.{k}": v for k, v in s0_tensors.items()} | {
        f"lora.{k}": v for k, v in lora_tensors.items()
    }

    s0_file = tmp_path / "s0.safetensors"
    lora_file = tmp_path / "lora.safetensors"
    bundle_file = tmp_path / "bundle.safetensors"
    _write_st(s0_file, s0_tensors, {"family": "dory2", "adapter_kind": "s0"})
    _write_st(lora_file, lora_tensors, {"family": "dory2", "adapter_kind": "lora", "lora_alpha": "8.0"})
    _write_st(bundle_file, bundle_tensors, {"family": "dory2", "adapter_kind": "bundle", "lora_alpha": "8.0"})

    # Kind mismatch must fail closed (e.g. passing a lora file as s_offset).
    with pytest.raises(ValueError, match="Adapter kind mismatch"):
        MLXDoryBackend(
            tmp_path,
            adapters=(("bad", "s_offset", lora_file),),
            model=fake_model,
            tokenizer=fake_tok,
        )

    backend = MLXDoryBackend(
        tmp_path,
        adapters=(
            ("s0_only", "s0", s0_file),
            ("lora_only", "lora", lora_file),
            ("joint", "bundle", bundle_file),
            ("combo", "composite", Path(f"s0:{s0_file}+lora:{lora_file}")),
        ),
        model=fake_model,
        tokenizer=fake_tok,
    )
    assert backend.adapters == ("s0_only", "lora_only", "joint", "combo")
    stats = backend.memory_stats()
    assert stats["quantized"] is False
    assert "bfloat16" in stats["weight_dtype"]

    orig_proj = layers[15].mixer.up_proj
    s0_j, off_j, lora_j = backend._adapter_map["joint"]
    assert s0_j is not None and off_j is None and lora_j is not None
    assert lora_j["layers.15.mixer.up_proj"][2] == pytest.approx(4.0)  # alpha=8 / rank=2

    with backend._apply_adapters(None, lora_j):
        x = mx.ones((1, 4), dtype=mx.float32)
        y = layers[15].mixer.up_proj(x)
        mx.eval(y)
        # x @ A^T = [2.0, 2.0]; @ B^T = [1.0]*8; * scale(4.0) = [4.0]*8
        assert float(y[0, 0].item()) == pytest.approx(4.0)
    # Original projection must be cleanly restored after context exit.
    assert layers[15].mixer.up_proj is orig_proj
