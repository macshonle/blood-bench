"""Common invariants for frozen-teacher supervision and optimizer updates."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

from .catalog import check_records_eval_overlap
from .dory_server import render_dory_chat

Example = tuple[list[int], list[int]]
TopK = list[tuple["torch.Tensor", "torch.Tensor"]]


def validate_teacher_manual(arm: str, loss: str, path: Path | None) -> None:
    if path is not None and (arm == "s0_snapshot" or loss != "kl"):
        raise ValueError("--teacher-manual requires KL distillation on a training arm")


def apply_teacher_manual(
    records: list[dict[str, Any]], path: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Preserve each exported teacher instruction and replace only its guide."""
    if path is None:
        return records, {}
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    if not text.strip():
        raise ValueError(f"Empty --teacher-manual at {path}")
    # Screen the bytes actually used, including manually edited or third-party guides.
    if check_records_eval_overlap([("teacher_manual", text)], ngram=12):
        raise ValueError(f"--teacher-manual at {path} overlaps held-out tasks")

    # Direct and edit records have different first paragraphs. Share the long
    # resulting strings without mutating messages shared with the student.
    contexts: dict[str, str] = {}
    updated = []
    for rec in records:
        messages = rec.get("teacher_messages")
        if not messages or messages[0].get("role") != "system":
            raise ValueError(f"--teacher-manual requires a leading teacher system message for {rec.get('id')}")
        content = messages[0].get("content")
        header = content.replace("\r\n", "\n").partition("\n\n")[0].strip() if isinstance(content, str) else ""
        if not header:
            raise ValueError(f"Missing teacher instruction for {rec.get('id')}")
        if header not in contexts:
            contexts[header] = header + "\n\n" + text
        system = {**messages[0], "content": contexts[header]}
        updated.append({**rec, "teacher_messages": [system, *messages[1:]]})
    return updated, {"teacher_manual_path": str(path), "teacher_manual_sha256": hashlib.sha256(raw).hexdigest()}


def validate_s0_options(
    arm: str, init_s0_path: Path | None, frozen_s0_path: Path | None, out_path: Path,
) -> None:
    """Check seed options before importing a training backend or loading weights."""
    if init_s0_path is not None and frozen_s0_path is not None:
        raise ValueError("--init-s0 and --frozen-s0 are mutually exclusive")
    if init_s0_path is not None and "s0" not in arm.split("+"):
        raise ValueError("--init-s0 requires an arm with trainable s0")
    if frozen_s0_path is not None:
        if arm not in ("d", "o", "o+d"):
            raise ValueError("--frozen-s0 requires d, o or o+d. Use --init-s0 for trainable s0")
        source = frozen_s0_path.resolve()
        for dest in (out_path, out_path.with_suffix(".meta.json")):
            if dest.resolve() == source or (source.exists() and dest.exists() and dest.samefile(source)):
                raise ValueError("--out would overwrite the --frozen-s0 checkpoint")


def _site_summary(per_site: dict[str, dict[str, float | None]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"per_site": per_site}
    for metric in next(iter(per_site.values())):
        values = [row[metric] for row in per_site.values() if row[metric] is not None]
        summary[f"mean_{metric}"] = fmean(values) if values else None
        summary[f"min_{metric}"] = min(values, default=None)
        summary[f"max_{metric}"] = max(values, default=None)
    return summary


def s0_training_stats(
    final: Mapping[str, torch.Tensor], initial: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Summarize trained S0. Zero denominators yield JSON null and are excluded from aggregates."""
    if not final or (initial is not None and final.keys() != initial.keys()):
        raise ValueError("Expected nonempty, matching S0 sites")
    norms: dict[str, dict[str, float | None]] = {}
    drift: dict[str, dict[str, float | None]] = {}
    for site, tensor in final.items():
        # Reduce one site at a time in FP64 without allocating extra GPU memory.
        end = tensor.detach().cpu().double().flatten()
        norm = end.norm().item()
        if not math.isfinite(norm):
            raise ValueError(f"Non-finite S0 at {site}")
        norms[site] = {"l2": norm}
        if initial is not None:
            start = initial[site].detach().cpu().double().flatten()
            base = start.norm().item()
            cosine = end.dot(start).item() / (norm * base) if norm and base else None
            drift[site] = {
                "rel_delta_l2": (end - start).norm().item() / base if base else None,
                "cos_vs_init": max(-1.0, min(1.0, cosine)) if cosine is not None else None,
            }
    result = {"s0_stats": _site_summary(norms)}
    if initial is not None:
        result["s0_init_drift"] = _site_summary(drift)
    return result


def window_size(index: int, total: int, grad_accum: int) -> int:
    """All microbatches in a partial window must use the same divisor."""
    if grad_accum < 1 or not 0 <= index < total:
        raise ValueError("Invalid accumulation window")
    return min(grad_accum, total - (index // grad_accum) * grad_accum)


def check_and_clip_gradients(params: list[torch.nn.Parameter], max_grad_norm: float) -> None:
    """Reject divergent updates before AdamW can change any parameter or optimizer state."""
    import torch

    if max_grad_norm > 0:
        try:
            torch.nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True)
        except RuntimeError as exc:
            if "non-finite" not in str(exc):
                raise
            raise ValueError("Non-finite gradient norm") from exc
    else:
        # Reduce on device to avoid a host synchronization per parameter.
        finite = [torch.isfinite(p.grad).all() for p in params if p.grad is not None]
        if finite and not torch.stack(finite).all():
            raise ValueError("Non-finite gradient")


def training_metadata(cfg: Any, model_dir: str | Path | None) -> dict[str, Any]:
    """Training settings shared by the Dory and Nemotron sidecars."""
    return {
        "model_dir": str(model_dir) if model_dir is not None else None,
        "kl_temp": cfg.kl_temp,
        "ce_weight": cfg.ce_weight,
        "top_k": cfg.top_k,
        "grad_accum": cfg.grad_accum,
        "warmup_ratio": cfg.warmup_ratio,
        "weight_decay": cfg.weight_decay,
        "max_grad_norm": cfg.max_grad_norm,
        "max_seq_len": cfg.max_seq_len,
        "max_records": cfg.max_records,
    }


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _update_tensor(digest, tensor: torch.Tensor) -> None:
    import torch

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
    teacher_manual_sha256: str | None = None,
    prefill_chunk_size: int | None = None,
) -> tuple[TopK, bool]:
    """Require identical supervised IDs and bind ordered cache contents to their inputs."""
    import torch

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
        if teacher_manual_sha256 is not None:
            meta["teacher_manual_sha256"] = teacher_manual_sha256
        if prefill_chunk_size is not None:
            # Old Dory prefixes could end inside a chunk, changing rounded logits.
            meta["prefill_chunk_size"] = prefill_chunk_size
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
