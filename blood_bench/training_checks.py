"""Common invariants for frozen-teacher supervision and optimizer updates."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from .dory_server import render_dory_chat

Example = tuple[list[int], list[int]]
TopK = list[tuple[torch.Tensor, torch.Tensor]]


def window_size(index: int, total: int, grad_accum: int) -> int:
    """All microbatches in a partial window must use the same divisor."""
    if grad_accum < 1 or not 0 <= index < total:
        raise ValueError("Invalid accumulation window")
    return min(grad_accum, total - (index // grad_accum) * grad_accum)


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _update_tensor(digest, tensor: torch.Tensor) -> None:
    digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
    # Stream large tensors in bounded pieces. A second CPU copy of a live
    # checkpoint can be larger than available system memory.
    flat = tensor.detach().contiguous().view(-1).view(torch.uint8)
    for chunk in flat.split(16 << 20):
        digest.update(memoryview(chunk.cpu().numpy()))


def _model_identity(model: torch.nn.Module) -> str:
    digest = hashlib.sha256(type(model).__qualname__.encode())
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        _update_tensor(digest, value)
    config = getattr(model, "config", getattr(model, "cfg", None))
    digest.update(_digest(config.to_dict() if hasattr(config, "to_dict") else config).encode())
    return digest.hexdigest()


def _tokenizer_identity(tokenizer: Any) -> str:
    backend = getattr(tokenizer, "_tok", tokenizer)
    backend = getattr(backend, "backend_tokenizer", backend)
    vocab = (backend.to_str() if hasattr(backend, "to_str") else
             backend.get_vocab() if hasattr(backend, "get_vocab") else None)
    return _digest([type(tokenizer).__module__, type(tokenizer).__qualname__, vocab,
                    getattr(tokenizer, "special_tokens_map", None),
                    getattr(tokenizer, "chat_template", None), inspect.getsource(render_dory_chat)])


def teacher_targets(
    *, model: torch.nn.Module, tokenizer: Any, cfg: Any, family: str, pack_sha256: str,
    teacher: list[Example], student: list[Example], compute: Callable[[], TopK],
) -> tuple[TopK, bool]:
    """Require identical supervised IDs and bind ordered cache contents to their inputs."""
    if not teacher or len(teacher) != len(student):
        raise ValueError("Teacher/student count mismatch")
    for (_, t), (_, s) in zip(teacher, student, strict=True):
        if not s or t != s:
            raise ValueError("Teacher/student target token mismatch")
    path: Path | None = cfg.teacher_cache_path
    meta = None
    hit = path is not None and path.is_file()
    if path is not None:
        meta = {
            "format": 2, "family": family, "model_sha256": _model_identity(model),
            "tokenizer_template_sha256": _tokenizer_identity(tokenizer),
            "distill_sha256": pack_sha256, "student_mode": cfg.student_mode,
            "teacher_ids_sha256": _digest(teacher), "student_ids_sha256": _digest(student),
            "passes": getattr(cfg, "passes", None), "top_k": cfg.top_k, "kl_temp": cfg.kl_temp,
            "max_seq_len": cfg.max_seq_len, "logits": "bfloat16", "torch": str(torch.__version__),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
            "device": next(model.parameters()).device.type,
        }
    if hit:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("meta") != meta:
            raise ValueError(f"Teacher cache metadata mismatch at {path}. Use a fresh cache.")
        topk = payload["topk"]
    else:
        topk = compute()
    if len(topk) != len(student):
        raise ValueError("Teacher cache row count mismatch")
    digest = hashlib.sha256()
    config = getattr(model, "config", getattr(model, "cfg", None))
    vocab = getattr(config, "vocab_size", None)
    for (ids, values), (_, target) in zip(topk, student, strict=True):
        if (ids.ndim != 2 or ids.shape != values.shape or ids.shape[0] != len(target)
                or ids.shape[1] != min(cfg.top_k, vocab or cfg.top_k)
                or ids.dtype not in (torch.int32, torch.int64) or not values.is_floating_point()
                or (ids < 0).any() or (vocab and (ids >= vocab).any())
                or not torch.isfinite(values).all()):
            raise ValueError("Teacher cache alignment or value mismatch")
        if path is not None:
            _update_tensor(digest, ids)
            _update_tensor(digest, values)
    if hit:
        if payload.get("topk_sha256") != digest.hexdigest():
            raise ValueError("Teacher cache payload mismatch")
    elif path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save({"meta": meta, "topk": topk, "topk_sha256": digest.hexdigest()}, tmp)
        tmp.replace(path)
    return topk, hit
