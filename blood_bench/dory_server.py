"""Self-contained MIT OpenAI-compatible server for Dory 2.0 4B (`blood-bench serve`).

Implements Dory 2.0's native chat and XML tool-calling template (`tools`,
`assistant.tool_calls`, `role: "tool"`, `<think>` history truncation), parses
`<tool_call><function=...><parameter=...>` blocks back into standard OpenAI
`message.tool_calls`, and supports hot-swappable recurrent `S0` and non-decaying
readout offset (`s_offset` / `O`) adapters across Apple Silicon (MLX) and CUDA
(PyTorch / Transformers).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import re
import socket
import struct
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .telemetry import is_wsl2, platform_info, snapshot_process_memory

logger = logging.getLogger(__name__)

# 1-indexed Gated DeltaProduct recurrent sites in Dory 2.0 4B (11 layers).
DORY_GDP_SITES: tuple[int, ...] = (15, 17, 19, 22, 24, 26, 29, 31, 33, 36, 38)
DORY_MODELS: dict[str, int] = {"dory-k4": 4, "dory-k2": 2, "dory-k4-thinking": 4}
THINKING_MODEL = "dory-k4-thinking"

TOOL_CALL_XML_RE = re.compile(
    r"<tool_call>\s*<function=([A-Za-z0-9_.-]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
PARAM_XML_RE = re.compile(
    r"<parameter=([A-Za-z0-9_.-]+)>\n?(.*?)\n?</parameter>",
    re.DOTALL,
)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _render_extra_keys(mapping: Any, handled: set[str]) -> str:
    if not isinstance(mapping, dict):
        return ""
    out: list[str] = []
    for key, val in mapping.items():
        if key in handled:
            continue
        if isinstance(val, (dict, list)):
            rendered = json.dumps(val, ensure_ascii=False)
        else:
            rendered = str(val)
        out.append(f"\n<{key}>{rendered}</{key}>")
    return "".join(out)


def _render_tools_block(tools: list[dict[str, Any]]) -> str:
    parts = ["# Tools\n\nYou have access to the following functions:\n\n<tools>"]
    for raw_tool in tools:
        tool = raw_tool.get("function") if isinstance(raw_tool.get("function"), dict) else raw_tool
        name = str(tool.get("name", ""))
        parts.append(f"\n<function>\n<name>{name}</name>")
        if "description" in tool and tool["description"] is not None:
            parts.append(f"\n<description>{str(tool['description']).strip()}</description>")
        parts.append("\n<parameters>")
        params = tool.get("parameters")
        if isinstance(params, dict):
            props = params.get("properties")
            if isinstance(props, dict):
                for pname, pfields in props.items():
                    if not isinstance(pfields, dict):
                        continue
                    parts.append("\n<parameter>")
                    parts.append(f"\n<name>{pname}</name>")
                    if "type" in pfields:
                        parts.append(f"\n<type>{pfields['type']}</type>")
                    if "description" in pfields and pfields["description"] is not None:
                        parts.append(f"\n<description>{str(pfields['description']).strip()}</description>")
                    if "enum" in pfields:
                        parts.append(f"\n<enum>{json.dumps(pfields['enum'], ensure_ascii=False)}</enum>")
                    parts.append(_render_extra_keys(pfields, {"name", "type", "description", "enum"}))
                    parts.append("\n</parameter>")
            parts.append(_render_extra_keys(params, {"type", "properties", "required"}))
            if "required" in params:
                parts.append(f"\n<required>{json.dumps(params['required'], ensure_ascii=False)}</required>")
        parts.append("\n</parameters>")
        parts.append(_render_extra_keys(tool, {"type", "name", "description", "parameters"}))
        parts.append("\n</function>")
    parts.append(
        "\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\n"
        "that can span\n"
        "multiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> "
        "block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE "
        "the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your "
        "current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>"
    )
    return "".join(parts)


def _strip_prior_thinking(content: str) -> str:
    if "</think>" in content:
        return "<think></think>" + content.rsplit("</think>", 1)[-1]
    if "<think>" in content:
        return "<think></think>" + content.split("<think>", 1)[0]
    return content


def render_dory_chat(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = False,
    medium_effort: bool = False,
    truncate_history_thinking: bool = True,
    add_generation_prompt: bool = True,
) -> str:
    """Render OpenAI chat messages + tools using Dory 2.0's native chat template."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    valid_roles = {"system", "user", "assistant", "tool"}
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in valid_roles:
            raise ValueError(f"Unsupported message role: {m.get('role') if isinstance(m, dict) else m!r}")

    if messages[0]["role"] == "system":
        system_message = str(messages[0].get("content") or "")
        loop_messages = messages[1:]
    else:
        system_message = ""
        loop_messages = messages

    last_user_idx = -1
    for i, m in enumerate(loop_messages):
        if m["role"] == "user":
            last_user_idx = i

    parts: list[str] = ["<|im_start|>system\n", system_message]
    if tools:
        if system_message:
            parts.append("\n\n")
        parts.append(_render_tools_block(tools))
    parts.append("<|im_end|>\n")

    n = len(loop_messages)
    for idx, msg in enumerate(loop_messages):
        role = msg["role"]
        if role == "assistant":
            reasoning = msg.get("reasoning_content")
            raw_content = msg.get("content")
            text_content = "" if raw_content is None else str(raw_content)
            if isinstance(reasoning, str) and reasoning.strip():
                content = f"<think>\n{reasoning}</think>{text_content}"
            else:
                if "<think>" not in text_content and "</think>" not in text_content:
                    content = "<think></think>" + text_content
                else:
                    content = text_content

            tool_calls = msg.get("tool_calls") or []
            include_content = not (truncate_history_thinking and idx < last_user_idx)
            if tool_calls:
                parts.append("<|im_start|>assistant\n")
                if content.strip():
                    if include_content:
                        parts.append(content.strip() + "\n")
                    else:
                        stripped = _strip_prior_thinking(content)
                        if stripped:
                            parts.append(stripped + "\n")
                else:
                    parts.append("<think></think>")
                for tc in tool_calls:
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    fn_name = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            args_dict = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            args_dict = {}
                    elif isinstance(raw_args, dict):
                        args_dict = raw_args
                    else:
                        args_dict = {}
                    parts.append(f"<tool_call>\n<function={fn_name}>\n")
                    for arg_k, arg_v in args_dict.items():
                        if isinstance(arg_v, (dict, list)):
                            rendered_v = json.dumps(arg_v, ensure_ascii=False)
                        else:
                            rendered_v = str(arg_v)
                        parts.append(f"<parameter={arg_k}>\n{rendered_v}\n</parameter>\n")
                    parts.append("</function>\n</tool_call>\n")
                parts.append("<|im_end|>\n")
            else:
                if not include_content and "<think>" in content and "</think>" in content:
                    content = _strip_prior_thinking(content)
                trimmed = content.strip()
                parts.append(f"<|im_start|>assistant\n{trimmed}<|im_end|>\n")
        elif role in ("user", "system"):
            body = str(msg.get("content") or "")
            if role == "user" and idx == last_user_idx and medium_effort:
                body = body + "\n\n{reasoning effort: efficient}"
            parts.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        elif role == "tool":
            prev_is_tool = idx > 0 and loop_messages[idx - 1]["role"] == "tool"
            next_is_tool = idx + 1 < n and loop_messages[idx + 1]["role"] == "tool"
            if not prev_is_tool:
                parts.append("<|im_start|>user\n")
            parts.append(f"<tool_response>\n{str(msg.get('content') or '')}\n</tool_response>\n")
            if not next_is_tool:
                parts.append("<|im_end|>\n")

    if add_generation_prompt:
        if enable_thinking:
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think></think>")
    return "".join(parts)


def _coerce_param_value(raw: str, schema_type: str | None) -> Any:
    if schema_type == "integer":
        try:
            return int(raw.strip())
        except ValueError:
            return raw
    if schema_type == "number":
        try:
            return float(raw.strip())
        except ValueError:
            return raw
    if schema_type == "boolean":
        low = raw.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return raw
    if schema_type in ("object", "array"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def parse_dory_tool_calls(
    raw_text: str,
    tools: list[dict[str, Any]] | None = None,
    *,
    thinking: bool = False,
) -> tuple[str, list[dict[str, Any]], str]:
    """Parse Dory XML `<tool_call>` blocks and optional `<think>` block from output.

    When `thinking=True`, the generation prompt already ended with `<think>\n`, so
    the completion begins inside reasoning and normally contains only `</think>`.
    An unclosed thinking block is treated as truncated reasoning with empty content.

    Returns `(clean_content, openai_tool_calls, reasoning_content)`.
    """
    reasoning = ""
    text = raw_text
    if thinking:
        if "</think>" in text:
            head, text = text.split("</think>", 1)
            if head.lstrip().startswith("<think>"):
                head = head.lstrip()[len("<think>") :]
            reasoning = head.strip()
        else:
            head = text.lstrip()
            if head.startswith("<think>"):
                head = head[len("<think>") :]
            return "", [], head.strip()
    else:
        think_match = THINK_BLOCK_RE.search(text)
        if think_match:
            reasoning = think_match.group(1).strip()
            text = text[: think_match.start()] + text[think_match.end() :]
        elif "</think>" in text:
            head, text = text.split("</think>", 1)
            reasoning = head.strip()

    schema_types: dict[str, dict[str, str]] = {}
    for raw_tool in tools or []:
        fn = raw_tool.get("function") if isinstance(raw_tool.get("function"), dict) else raw_tool
        fname = str(fn.get("name", ""))
        props = (fn.get("parameters") or {}).get("properties") or {}
        if fname and isinstance(props, dict):
            schema_types[fname] = {
                str(k): str(v.get("type", ""))
                for k, v in props.items()
                if isinstance(v, dict)
            }

    calls: list[dict[str, Any]] = []
    for idx, match in enumerate(TOOL_CALL_XML_RE.finditer(text), start=1):
        fn_name = match.group(1).strip()
        body = match.group(2)
        param_types = schema_types.get(fn_name, {})
        args: dict[str, Any] = {}
        for pmatch in PARAM_XML_RE.finditer(body):
            pname = pmatch.group(1).strip()
            pval = pmatch.group(2)
            args[pname] = _coerce_param_value(pval, param_types.get(pname))
        calls.append(
            {
                "id": f"call_dory_{idx}_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )

    clean_content = TOOL_CALL_XML_RE.sub("", text).strip()
    return clean_content, calls, reasoning


def load_safetensors_with_meta(
    path: Path,
) -> tuple[dict[str, tuple[tuple[int, ...], bytes]], dict[str, str]]:
    """Pure-stdlib safetensors reader returning `({name: (shape, raw_f32_bytes)}, metadata)`."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file: {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_base = 8 + header_len
    meta_out: dict[str, str] = {}
    if isinstance(header.get("__metadata__"), dict):
        meta_out = {str(k): str(v) for k, v in header["__metadata__"].items()}
    out: dict[str, tuple[tuple[int, ...], bytes]] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        if meta.get("dtype") != "F32":
            raise ValueError(f"Expected F32 tensor for {key}, got {meta.get('dtype')}")
        start, end = meta["data_offsets"]
        out[key] = (tuple(int(d) for d in meta["shape"]), raw[data_base + start : data_base + end])
    return out, meta_out


def load_safetensors_f32(path: Path) -> dict[str, tuple[tuple[int, ...], bytes]]:
    """Pure-stdlib safetensors reader returning `{name: (shape, raw_f32_bytes)}`."""
    tensors, _ = load_safetensors_with_meta(path)
    return tensors


def parse_adapter_spec(value: str) -> tuple[str, str, Path]:
    """Parse `NAME=[s0:|s_offset:|lora:|bundle:]PATH` or `+`-joined composite specs.

    For single-component specs, returns `(name, kind, Path(path_str))`.
    For `+`-joined composite specs (e.g. `combo=s0:a.safetensors+s_offset:b.safetensors`),
    returns `(name, "composite", Path(spec))` where `spec` preserves the raw `+`-joined string.
    """
    name, sep, spec = value.partition("=")
    if not sep or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise argparse.ArgumentTypeError("Expected NAME=[s0:|s_offset:|lora:|bundle:]PATH")
    if "+" in spec:
        parts = [p for p in spec.split("+") if p]
        if len(parts) < 2:
            raise argparse.ArgumentTypeError("Composite adapter spec requires at least two components separated by '+'")
        for part in parts:
            kind, colon, path_str = part.partition(":")
            if not colon or kind not in ("s0", "s_offset", "lora", "bundle") or not path_str:
                raise argparse.ArgumentTypeError(
                    "Each composite component must use s0:PATH, s_offset:PATH, lora:PATH, or bundle:PATH"
                )
        return name, "composite", Path(spec)
    kind, colon, path_str = spec.partition(":")
    if not colon:
        kind, path_str = "s_offset", spec
    if kind not in ("s0", "s_offset", "lora", "bundle") or not path_str:
        raise argparse.ArgumentTypeError("Expected s0:PATH, s_offset:PATH, lora:PATH, or bundle:PATH")
    return name, kind, Path(path_str)


@dataclass(frozen=True)
class ChatRequest:
    model: str
    k: int
    prompt: str
    tools: list[dict[str, Any]]
    max_tokens: int
    temperature: float
    top_p: float
    seed: int | None
    thinking: bool
    adapter: str


class UnknownModelError(ValueError):
    pass


def parse_chat_request(body: Any, adapters: tuple[str, ...] = ()) -> ChatRequest:
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")
    model = body.get("model")
    if not isinstance(model, str):
        raise UnknownModelError("Unknown model")
    base, sep, adapter = model.partition(":")
    if base not in DORY_MODELS or (sep and adapter not in adapters):
        raise UnknownModelError(f"Unknown model: {model}")
    tools = body.get("tools") or []
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    thinking = base == THINKING_MODEL
    prompt = render_dory_chat(
        body.get("messages"),
        tools=tools,
        enable_thinking=thinking,
        medium_effort=thinking,
    )
    limit = body.get("max_completion_tokens", body.get("max_tokens", 1024))
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("max_tokens must be a positive integer")
    temp = float(body.get("temperature", 0.0))
    top_p = float(body.get("top_p", 1.0))
    seed = body.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("seed must be an integer")
    return ChatRequest(
        model=model,
        k=DORY_MODELS[base],
        prompt=prompt,
        tools=tools,
        max_tokens=min(limit, 8192 if thinking else 4096),
        temperature=temp,
        top_p=top_p,
        seed=seed,
        thinking=thinking,
        adapter=adapter,
    )


class BaseDoryBackend:
    """Minimal backend contract implemented by MLX (macOS) and PyTorch/CUDA (Linux)."""

    backend_name: str = "unknown"
    adapters: tuple[str, ...] = ()

    def memory_stats(self) -> dict[str, Any]:
        """Return backend-specific device memory statistics (MiB)."""
        return {}

    def generate(self, req: ChatRequest) -> tuple[str, int, int, str]:
        """Return `(raw_text, prompt_tokens, completion_tokens, finish_reason)`."""
        raise NotImplementedError


def _read_offset_mlx(query: Any, offset: Any) -> Any:
    b, t, hk, dk = query.shape
    hv, dv, _ = offset.shape
    weights = offset.reshape(hk, -1, dk).swapaxes(-1, -2)
    result = query.swapaxes(1, 2) @ weights
    return result.swapaxes(1, 2).reshape(b, t, hv, dv)


def _offset_gdp_mlx(m: Any, offset: Any, x: Any, mask: Any, cache: Any) -> Any:
    import mlx.core as mx
    from mlx import nn
    from mlx_lm.models.gated_delta import gated_delta_kernel, normalize_qk

    if mask is not None or cache is None:
        raise ValueError("Expected an unpadded serving cache")
    b, t, _ = x.shape
    steps, hk, hv, dk, dv = m.m, m.hk, m.hv, m.dk, m.dv
    tail, state = cache[0], cache[1]
    keep = m.kernel_size - 1
    if tail is None:
        tail = mx.zeros((b, keep, m.conv_dim), x.dtype)
    mixed = mx.concatenate([m.v_proj(x), m.k_proj(x), m.q_proj(x)], -1)
    conv_in = mx.concatenate([tail, mixed], axis=1)
    cache[0] = mx.contiguous(conv_in[:, -keep:])
    conv = nn.silu(m.conv1d(conv_in))
    v, k, q = mx.split(conv, [steps * m.vd, steps * (m.vd + m.kd)], -1)
    v = v.reshape(b, t * steps, hv, dv)
    k = k.reshape(b, t * steps, hk, dk)
    q, k = normalize_qk(q.reshape(b, t, 1, hk, dk), k, inv_scale=dk**-0.5, eps=1e-6)
    q = q.astype(mx.float32)
    zeros = mx.zeros((b, t, steps - 1, hk, dk), q.dtype)
    virtual = mx.concatenate([zeros, q], axis=2).reshape(k.shape)
    a = m.a_proj(x).astype(mx.float32)
    decay = mx.exp(-mx.exp(m.A_log.astype(mx.float32)) * nn.softplus(a + m.dt_bias))
    ones = mx.ones((b, t, steps - 1, hv), mx.float32)
    g = mx.concatenate([decay[:, :, None], ones], axis=2).reshape(b, t * steps, hv)
    beta = mx.sigmoid(m.b_proj(x)).reshape(b, t * steps, hv)
    if state is None:
        state = mx.zeros((b, hv, dv, dk), mx.float32)
    base, cache[1] = gated_delta_kernel(virtual, k, v, g, beta, state)
    cache.advance(t)
    out = base[:, steps - 1 :: steps] + _read_offset_mlx(q[:, :, 0], offset)
    out = out.reshape(b, t, m.vd).astype(x.dtype)
    y = out.astype(mx.float32) * nn.silu(m.z_proj(x).astype(mx.float32))
    y = mx.fast.rms_norm(y.reshape(b, t, hk, -1), None, m.eps)
    return m.out_proj((y.reshape(b, t, m.vd) * m.norm.weight).astype(x.dtype))


def make_mlx_cache(model: Any, s0: dict[str, Any] | None = None):
    """Seed every GDP loop using MLX's compact layout, shared by serving and timing."""
    cache = model.make_cache()
    if s0 is None:
        return cache
    if not hasattr(model, "_cache_plan") or set(s0) != {f"p{i}" for i in DORY_GDP_SITES}:
        raise ValueError("MLX S0 requires a per-loop cache plan and all Dory GDP sites")
    plan, count = model._cache_plan()
    if count != len(cache):
        raise ValueError("Inconsistent MLX cache size")
    seeded = set()
    for site in DORY_GDP_SITES:
        for loop in range(model.args.n_recurrent_loops):
            slot = plan.get((site - 1, loop))
            if (slot is None or not 0 <= slot < count or slot in seeded
                    or model.args.layer_types[site - 1] != "linear_attention"):
                raise ValueError("Incompatible Dory MLX recurrent cache layout")
            cache[slot][1] = s0[f"p{site}"][None, ...]
            seeded.add(slot)
    return cache


class _MLXLoRALinear:
    """Lightweight unmerged LoRA wrapper matching scripts/bench_latency.py and dory_torch.py."""

    def __init__(self, base: Any, a: Any, b: Any, scale: float) -> None:
        self.base = base
        self.a = a
        self.b = b
        self.scale = scale

    def __call__(self, x: Any) -> Any:
        delta = (x @ self.a.astype(x.dtype).T) @ self.b.astype(x.dtype).T
        return self.base(x) + delta * self.scale


_ALLOWED_LORA_PROJS = frozenset({"up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj", "z_proj", "out_proj"})


def _iter_adapter_paths(
    s0_path: Path | None,
    s_offset_path: Path | None,
    lora_path: Path | None,
    adapters: tuple[tuple[str, str, Path], ...],
) -> list[Path]:
    paths: list[Path] = []
    for p in (s0_path, s_offset_path, lora_path):
        if p is not None:
            paths.append(Path(p))
    for _, kind, path in adapters:
        if kind == "composite":
            for part in str(path).split("+"):
                _, _, sub_path = part.partition(":")
                paths.append(Path(sub_path))
        else:
            paths.append(Path(path))
    return paths


class MLXDoryBackend(BaseDoryBackend):
    """Apple Silicon MLX backend for Dory 2.0 4B with S0, O (s_offset), LoRA, bundle, and composite hooks."""

    backend_name: str = "mlx"

    def memory_stats(self) -> dict[str, Any]:
        mx = self._mx
        mib = 1024.0 * 1024.0
        out: dict[str, Any] = {
            "kind": "apple_unified_metal",
            "weight_dtype": self._weight_dtype,
            "quantized": self._quantized,
        }
        for attr, key in (
            ("get_active_memory", "active_mib"),
            ("get_peak_memory", "peak_mib"),
            ("get_cache_memory", "cache_mib"),
        ):
            fn = getattr(mx, attr, None)
            if callable(fn):
                out[key] = round(float(fn()) / mib, 2)
        return out

    def __init__(
        self,
        model_dir: Path,
        *,
        s0_path: Path | None = None,
        s_offset_path: Path | None = None,
        lora_path: Path | None = None,
        adapters: tuple[tuple[str, str, Path], ...] = (),
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        for p in _iter_adapter_paths(s0_path, s_offset_path, lora_path, adapters):
            if not p.is_file():
                raise FileNotFoundError(f"Adapter file not found: {p}")

        import mlx.core as mx
        import numpy as np

        self._mx = mx
        self._np = np
        self._lock = threading.Lock()
        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            import mlx_lm

            self.model, self.tokenizer = mlx_lm.load(
                str(model_dir),
                tokenizer_config={"trust_remote_code": True},
                trust_remote_code=True,
            )
        self.eos_ids = set(getattr(self.tokenizer, "eos_token_ids", []) or [])
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))

        inner = getattr(self.model, "model", None)
        embed = getattr(inner, "embed_tokens", None) if inner is not None else None
        self._weight_dtype = str(getattr(getattr(embed, "weight", None), "dtype", "unknown"))
        layers = getattr(inner, "layers", ()) if inner is not None else ()
        self._quantized = any(
            hasattr(getattr(getattr(layer, "mixer", None), proj, None), "scales")
            for layer in layers
            for proj in _ALLOWED_LORA_PROJS
        )

        def _to_array(shape: tuple[int, ...], buf: bytes, name: str) -> Any:
            arr = np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite adapter tensor: {name}")
            return mx.array(arr)

        def _parse_lora(
            raw_map: dict[str, tuple[tuple[int, ...], bytes]],
            meta: dict[str, str],
            *,
            prefix: str = "",
        ) -> dict[str, tuple[Any, Any, float]]:
            alpha = float(meta.get("lora_alpha", "16.0"))
            if not np.isfinite(alpha) or alpha <= 0:
                raise ValueError(f"Invalid lora_alpha: {alpha}")
            grouped: dict[str, dict[str, Any]] = {}
            for k, (shape, buf) in raw_map.items():
                if prefix and not k.startswith(prefix):
                    continue
                sub = k[len(prefix) :] if prefix else k
                if sub.endswith(".lora_A"):
                    mod = sub[: -len(".lora_A")]
                    grouped.setdefault(mod, {})["A"] = _to_array(shape, buf, k)
                elif sub.endswith(".lora_B"):
                    mod = sub[: -len(".lora_B")]
                    grouped.setdefault(mod, {})["B"] = _to_array(shape, buf, k)
            out: dict[str, tuple[Any, Any, float]] = {}
            for mod, pair in grouped.items():
                if "A" not in pair or "B" not in pair:
                    raise ValueError(f"Incomplete LoRA pair for {mod}")
                a_arr, b_arr = pair["A"], pair["B"]
                rank = int(a_arr.shape[0])
                if rank < 1 or int(b_arr.shape[1]) != rank:
                    raise ValueError(f"LoRA rank mismatch for {mod}")
                self._resolve_lora_target(mod, a_arr.shape, b_arr.shape)
                out[mod] = (a_arr, b_arr, alpha / float(rank))
            if out:
                mx.eval([t for a_t, b_t, _ in out.values() for t in (a_t, b_t)])
            return out

        def _load_component(
            kind: str, path: Path
        ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, tuple[Any, Any, float]] | None]:
            raw_map, meta = load_safetensors_with_meta(path)
            fam = meta.get("family")
            if fam and fam != "dory2":
                raise ValueError(f"Expected family='dory2' adapter, got {fam!r}: {path}")
            declared = meta.get("adapter_kind")
            if declared and declared != kind and not (kind == "bundle" and declared == "bundle"):
                raise ValueError(f"Adapter kind mismatch for {path}: spec={kind!r}, file={declared!r}")
            if kind == "s0":
                d = {k: _to_array(s, b, k) for k, (s, b) in raw_map.items()}
                mx.eval(d)
                return d, None, None
            if kind == "s_offset":
                d = {k: _to_array(s, b, k) for k, (s, b) in raw_map.items()}
                mx.eval(d)
                return None, d, None
            if kind == "lora":
                pref = "lora." if any(k.startswith("lora.") for k in raw_map) else ""
                lora_d = _parse_lora(raw_map, meta, prefix=pref)
                if not lora_d:
                    raise ValueError(f"No LoRA tensors found in {path}")
                return None, None, lora_d
            if kind == "bundle":
                s0_d = {
                    k[len("s0.") :]: _to_array(s, b, k)
                    for k, (s, b) in raw_map.items()
                    if k.startswith("s0.")
                }
                off_d = {
                    k[len("s_offset.") :]: _to_array(s, b, k)
                    for k, (s, b) in raw_map.items()
                    if k.startswith("s_offset.")
                }
                if s0_d:
                    mx.eval(s0_d)
                if off_d:
                    mx.eval(off_d)
                lora_d = _parse_lora(raw_map, meta, prefix="lora.")
                if not (s0_d or off_d or lora_d):
                    raise ValueError(f"No recognized bundle tensors found in {path}")
                return (s0_d or None), (off_d or None), (lora_d or None)
            raise ValueError(f"Unsupported adapter kind: {kind!r}")

        def _load_plain(p: Path | None, kind: str) -> Any:
            if p is None:
                return None
            s0_c, off_c, lora_c = _load_component(kind, p)
            return s0_c if kind == "s0" else (off_c if kind == "s_offset" else lora_c)

        self.default_triple = (
            _load_plain(s0_path, "s0"),
            _load_plain(s_offset_path, "s_offset"),
            _load_plain(lora_path, "lora"),
        )
        self._adapter_map: dict[
            str,
            tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, tuple[Any, Any, float]] | None],
        ] = {}
        for name, kind, path in adapters:
            if kind == "composite":
                s0_m: dict[str, Any] | None = None
                off_m: dict[str, Any] | None = None
                lora_m: dict[str, tuple[Any, Any, float]] | None = None
                for part in str(path).split("+"):
                    ckind, _, cpath = part.partition(":")
                    s0_c, off_c, lora_c = _load_component(ckind, Path(cpath))
                    if s0_c:
                        s0_m = {**(s0_m or {}), **s0_c}
                    if off_c:
                        off_m = {**(off_m or {}), **off_c}
                    if lora_c:
                        lora_m = {**(lora_m or {}), **lora_c}
                self._adapter_map[name] = (s0_m, off_m, lora_m)
            else:
                self._adapter_map[name] = _load_component(kind, path)
        self.adapters = tuple(self._adapter_map.keys())

    def _resolve_lora_target(
        self, key: str, a_shape: tuple[int, ...], b_shape: tuple[int, ...]
    ) -> tuple[Any, str, Any]:
        parts = key.split(".")
        if (
            len(parts) != 4
            or parts[0] != "layers"
            or parts[2] != "mixer"
            or not parts[1].isdigit()
            or parts[3] not in _ALLOWED_LORA_PROJS
        ):
            raise ValueError(f"Unexpected MLX LoRA target: {key}")
        idx = int(parts[1])
        layers = self.model.model.layers
        if str(idx) != parts[1] or idx >= len(layers):
            raise ValueError(f"Out-of-range MLX LoRA layer: {key}")
        mixer = layers[idx].mixer
        proj = getattr(mixer, parts[3], None)
        if proj is None or hasattr(proj, "scales"):
            raise ValueError(f"Expected dense, unquantized MLX projection for LoRA target {key}")
        if tuple(proj.weight.shape) != (int(b_shape[0]), int(a_shape[1])):
            raise ValueError(
                f"LoRA shape mismatch for {key}: weight={tuple(proj.weight.shape)}, "
                f"expected={(int(b_shape[0]), int(a_shape[1]))}"
            )
        return mixer, parts[3], proj

    @contextmanager
    def _apply_adapters(
        self,
        offsets: dict[str, Any] | None,
        lora: dict[str, tuple[Any, Any, float]] | None,
    ):
        from functools import partial

        with ExitStack() as stack:
            if lora is not None:
                for key, (a_arr, b_arr, scale) in lora.items():
                    mixer, attr, proj = self._resolve_lora_target(key, a_arr.shape, b_arr.shape)
                    stack.callback(setattr, mixer, attr, proj)
                    setattr(mixer, attr, _MLXLoRALinear(proj, a_arr, b_arr, scale))
            if offsets is not None:
                for site in DORY_GDP_SITES:
                    layer = self.model.model.layers[site - 1]
                    mixer = layer.mixer
                    stack.callback(setattr, layer, "mixer", mixer)
                    layer.mixer = partial(_offset_gdp_mlx, mixer, offsets[f"p{site}"])
            yield

    def generate(self, req: ChatRequest) -> tuple[str, int, int, str]:
        mx = self._mx
        from mlx_lm.sample_utils import apply_top_p

        s0, offsets, lora = self._adapter_map[req.adapter] if req.adapter else self.default_triple
        tokens = self.tokenizer.encode(req.prompt, add_special_tokens=False)
        with self._lock:
            if hasattr(self.model, "set_loops"):
                self.model.set_loops(req.k)
            cache = make_mlx_cache(self.model, s0)
            key = mx.random.key((req.seed or 421) % 2**64)
            generated: list[int] = []
            finish_reason = "length"
            with self._apply_adapters(offsets, lora):
                chunk = 512
                hidden = None
                for i in range(0, len(tokens), chunk):
                    hidden = self.model(mx.array([tokens[i : i + chunk]]), cache=cache)
                    if i + chunk < len(tokens):
                        mx.eval([c.state for c in cache])
                logits = hidden[:, -1]
                for _ in range(req.max_tokens):
                    if req.temperature == 0 or req.top_p == 0:
                        tok_id = int(mx.argmax(logits, axis=-1).item())
                    else:
                        scaled = logits.astype(mx.float32) / req.temperature
                        if req.top_p < 1.0:
                            logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
                            scaled = apply_top_p(logp, req.top_p)
                        key, draw = mx.random.split(key)
                        tok_id = int(mx.random.categorical(scaled, axis=-1, key=draw).item())
                    if tok_id in self.eos_ids:
                        finish_reason = "stop"
                        break
                    generated.append(tok_id)
                    logits = self.model(mx.array([[tok_id]]), cache=cache)[:, -1]
            text = self.tokenizer.decode(generated, skip_special_tokens=False)
            return text, len(tokens), len(generated), finish_reason


class TorchDoryBackend(BaseDoryBackend):
    """CUDA / PyTorch backend for RTX 4090 and RTX PRO 6000 96GB with S0 and O hooks."""

    backend_name: str = "torch"

    def memory_stats(self) -> dict[str, Any]:
        torch = self._torch
        mib = 1024.0 * 1024.0
        if self._device.type == "cuda" and torch.cuda.is_available():
            from .dory_torch import fla_chunk_gdr_available

            idx = self._device.index if self._device.index is not None else torch.cuda.current_device()
            free_b, total_b = torch.cuda.mem_get_info(idx)
            return {
                "kind": "cuda_wsl2" if is_wsl2() else "cuda_linux",
                "device": torch.cuda.get_device_name(idx),
                "fla_chunk_gdr": fla_chunk_gdr_available(),
                "allocated_mib": round(torch.cuda.memory_allocated(idx) / mib, 2),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated(idx) / mib, 2),
                "reserved_mib": round(torch.cuda.memory_reserved(idx) / mib, 2),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved(idx) / mib, 2),
                "driver_free_mib": round(free_b / mib, 2),
                "driver_total_mib": round(total_b / mib, 2),
            }
        return {"kind": "torch_cpu"}

    def __init__(
        self,
        model_id_or_dir: str,
        *,
        s0_path: Path | None = None,
        s_offset_path: Path | None = None,
        lora_path: Path | None = None,
        adapters: tuple[tuple[str, str, Path], ...] = (),
        device: str | None = None,
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        # Validate all referenced files upfront (fail-closed before loading weights).
        def _iter_adapter_paths() -> list[Path]:
            paths: list[Path] = []
            for p in (s0_path, s_offset_path, lora_path):
                if p is not None:
                    paths.append(Path(p))
            for _, kind, path in adapters:
                if kind == "composite":
                    for part in str(path).split("+"):
                        _, _, sub_path = part.partition(":")
                        paths.append(Path(sub_path))
                else:
                    paths.append(Path(path))
            return paths

        for p in _iter_adapter_paths():
            if not p.is_file():
                raise FileNotFoundError(f"Adapter file not found: {p}")

        import numpy as np
        import torch

        from .dory_torch import DoryTokenizer, DoryTorchModel

        self._torch = torch
        self._lock = threading.Lock()
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = torch.device(resolved_device)

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            folder = Path(model_id_or_dir)
            if not folder.is_dir():
                from huggingface_hub import snapshot_download

                folder = Path(snapshot_download(repo_id=model_id_or_dir))
            dtype = torch.bfloat16 if self._device.type == "cuda" else torch.float32
            self.tokenizer = DoryTokenizer(folder)
            self.model = DoryTorchModel.from_folder(folder, device=self._device, dtype=dtype)

        self.eos_ids = set(getattr(self.tokenizer, "eos_ids", set()) or set())

        def _to_tensor(shape: tuple[int, ...], buf: bytes) -> Any:
            return torch.from_numpy(np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()).to(
                device=self._device, dtype=torch.float32
            )

        def _parse_lora(
            raw_map: dict[str, tuple[tuple[int, ...], bytes]],
            meta: dict[str, str],
            *,
            prefix: str = "",
        ) -> dict[str, tuple[Any, Any, float]]:
            alpha = float(meta.get("lora_alpha", "16.0"))
            grouped: dict[str, dict[str, Any]] = {}
            for k, (shape, buf) in raw_map.items():
                if prefix and not k.startswith(prefix):
                    continue
                sub = k[len(prefix) :] if prefix else k
                if sub.endswith(".lora_A"):
                    mod = sub[: -len(".lora_A")]
                    grouped.setdefault(mod, {})["A"] = _to_tensor(shape, buf)
                elif sub.endswith(".lora_B"):
                    mod = sub[: -len(".lora_B")]
                    grouped.setdefault(mod, {})["B"] = _to_tensor(shape, buf)
            out: dict[str, tuple[Any, Any, float]] = {}
            for mod, pair in grouped.items():
                if "A" not in pair or "B" not in pair:
                    raise ValueError(f"Incomplete LoRA pair for {mod}")
                rank = int(pair["A"].shape[0])
                scale = alpha / float(rank)
                out[mod] = (pair["A"], pair["B"], scale)
            return out

        def _load_component(
            kind: str, path: Path
        ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, tuple[Any, Any, float]] | None]:
            raw_map, meta = load_safetensors_with_meta(path)
            if kind == "s0":
                return {k: _to_tensor(s, b) for k, (s, b) in raw_map.items()}, None, None
            if kind == "s_offset":
                return None, {k: _to_tensor(s, b) for k, (s, b) in raw_map.items()}, None
            if kind == "lora":
                pref = "lora." if any(k.startswith("lora.") for k in raw_map) else ""
                return None, None, _parse_lora(raw_map, meta, prefix=pref)
            if kind == "bundle":
                s0_d = {
                    k[len("s0.") :]: _to_tensor(s, b)
                    for k, (s, b) in raw_map.items()
                    if k.startswith("s0.")
                }
                off_d = {
                    k[len("s_offset.") :]: _to_tensor(s, b)
                    for k, (s, b) in raw_map.items()
                    if k.startswith("s_offset.")
                }
                lora_d = _parse_lora(raw_map, meta, prefix="lora.")
                return (s0_d or None), (off_d or None), (lora_d or None)
            raise ValueError(f"Unsupported adapter kind: {kind!r}")

        def _load_plain(p: Path | None, kind: str) -> Any:
            if p is None:
                return None
            s0_c, off_c, lora_c = _load_component(kind, p)
            return s0_c if kind == "s0" else (off_c if kind == "s_offset" else lora_c)

        self.default_triple = (
            _load_plain(s0_path, "s0"),
            _load_plain(s_offset_path, "s_offset"),
            _load_plain(lora_path, "lora"),
        )
        self._adapter_map: dict[
            str,
            tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, tuple[Any, Any, float]] | None],
        ] = {}
        for name, kind, path in adapters:
            if kind == "composite":
                s0_m: dict[str, Any] | None = None
                off_m: dict[str, Any] | None = None
                lora_m: dict[str, tuple[Any, Any, float]] | None = None
                for part in str(path).split("+"):
                    ckind, _, cpath = part.partition(":")
                    s0_c, off_c, lora_c = _load_component(ckind, Path(cpath))
                    if s0_c:
                        s0_m = {**(s0_m or {}), **s0_c}
                    if off_c:
                        off_m = {**(off_m or {}), **off_c}
                    if lora_c:
                        lora_m = {**(lora_m or {}), **lora_c}
                self._adapter_map[name] = (s0_m, off_m, lora_m)
            else:
                self._adapter_map[name] = _load_component(kind, path)
        self.adapters = tuple(self._adapter_map.keys())

    def generate(self, req: ChatRequest) -> tuple[str, int, int, str]:
        torch = self._torch
        s0, offsets, lora = self._adapter_map[req.adapter] if req.adapter else self.default_triple
        tokens = self.tokenizer.encode(req.prompt)
        if not tokens:
            return "", 0, 0, "stop"
        with self._lock, torch.inference_mode():
            self.model.set_loops(req.k)
            cache = self.model.make_cache(s0=s0)
            gen: torch.Generator | None = None
            if req.seed is not None:
                gen = torch.Generator(device=self._device)
                gen.manual_seed(int(req.seed) % 2**63)

            chunk = 512
            logits = None
            for i in range(0, len(tokens), chunk):
                ids = torch.tensor([tokens[i : i + chunk]], dtype=torch.long, device=self._device)
                logits = self.model(ids, passes=req.k, cache=cache, s_offset=offsets, lora=lora)[:, -1, :]

            assert logits is not None
            generated: list[int] = []
            finish_reason = "length"
            for _ in range(req.max_tokens):
                if req.temperature <= 0.0 or req.top_p <= 0.0:
                    tok_id = int(torch.argmax(logits, dim=-1).item())
                else:
                    scaled = logits.float() / req.temperature
                    if req.top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                        probs = torch.softmax(sorted_logits, dim=-1)
                        cumprobs = torch.cumsum(probs, dim=-1)
                        remove = cumprobs - probs > req.top_p
                        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                        probs = torch.softmax(sorted_logits, dim=-1)
                        picked = torch.multinomial(probs, num_samples=1, generator=gen)
                        tok_id = int(sorted_idx.gather(-1, picked).item())
                    else:
                        probs = torch.softmax(scaled, dim=-1)
                        tok_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
                if tok_id in self.eos_ids:
                    finish_reason = "stop"
                    break
                generated.append(tok_id)
                step_ids = torch.tensor([[tok_id]], dtype=torch.long, device=self._device)
                logits = self.model(step_ids, passes=req.k, cache=cache, s_offset=offsets, lora=lora)[:, -1, :]

            text = self.tokenizer.decode(generated)
            return text, len(tokens), len(generated), finish_reason


def handle_chat_completion(body: Any, backend: BaseDoryBackend) -> tuple[int, dict[str, Any]]:
    """Process one OpenAI `/v1/chat/completions` JSON payload without requiring a socket."""
    try:
        req = parse_chat_request(body, adapters=backend.adapters)
    except UnknownModelError as exc:
        return 404, {"error": {"message": str(exc), "type": "invalid_request_error"}}
    except ValueError as exc:
        return 400, {"error": {"message": str(exc), "type": "invalid_request_error"}}

    try:
        raw_text, prompt_toks, comp_toks, finish_reason = backend.generate(req)
    except Exception as exc:
        logger.exception("Generation failed")
        return 500, {"error": {"message": f"Generation failed: {exc}", "type": "server_error"}}

    content, tool_calls, reasoning = parse_dory_tool_calls(
        raw_text, tools=req.tools, thinking=req.thinking
    )
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"

    return (
        200,
        {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
            },
        },
    )


class _DoryHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        logger.info("%s - " + fmt, self.address_string(), *args)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_error(self, message: str, status: int = 400) -> None:
        self._send_json({"error": {"message": message, "type": "invalid_request_error"}}, status)

    def do_GET(self) -> None:
        if self.path == "/health":
            backend = self.server.backend  # type: ignore[attr-defined]
            self._send_json(
                {
                    "status": "ok",
                    "models": list(DORY_MODELS),
                    "backend": getattr(backend, "backend_name", "unknown"),
                    "memory": backend.memory_stats(),
                    "process": snapshot_process_memory(),
                    "platform": platform_info(),
                }
            )
            return
        if self.path == "/v1/models":
            names = list(DORY_MODELS)
            for adapter in self.server.backend.adapters:  # type: ignore[attr-defined]
                names.extend(f"{base}:{adapter}" for base in DORY_MODELS)
            self._send_json(
                {
                    "object": "list",
                    "data": [
                        {"id": name, "object": "model", "owned_by": "blood-bench", "created": 0}
                        for name in names
                    ],
                }
            )
            return
        self._send_error("Unknown endpoint", 404)

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_error("Unknown endpoint", 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4 * 1024 * 1024:
                self._send_error("Expected JSON body up to 4 MiB")
                return
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error(str(exc), 400)
            return

        status, payload = handle_chat_completion(body, self.server.backend)  # type: ignore[attr-defined]
        self._send_json(payload, status=status)


class DoryHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, host: str, port: int, backend: BaseDoryBackend) -> None:
        addr = ipaddress.ip_address("127.0.0.1" if host == "localhost" else host)
        if not addr.is_loopback:
            raise ValueError("DoryHTTPServer binds to loopback addresses only")
        self.address_family = socket.AF_INET6 if addr.version == 6 else socket.AF_INET
        self.backend = backend
        super().__init__((str(addr), port), _DoryHTTPHandler)


def build_backend(
    *,
    backend: str,
    model_dir: str,
    s0_path: Path | None = None,
    s_offset_path: Path | None = None,
    lora_path: Path | None = None,
    adapters: tuple[tuple[str, str, Path], ...] = (),
) -> BaseDoryBackend:
    selected = backend
    if selected == "auto":
        try:
            import mlx.core  # noqa: F401

            selected = "mlx"
        except ImportError:
            selected = "torch"
    if selected == "mlx":
        return MLXDoryBackend(
            Path(model_dir),
            s0_path=s0_path,
            s_offset_path=s_offset_path,
            lora_path=lora_path,
            adapters=adapters,
        )
    if selected == "torch":
        return TorchDoryBackend(
            model_dir,
            s0_path=s0_path,
            s_offset_path=s_offset_path,
            lora_path=lora_path,
            adapters=adapters,
        )
    raise ValueError(f"Unsupported backend: {backend}")
