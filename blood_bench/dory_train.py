"""Self-contained MIT Wave 1 trainer for Dory 2.0 4B recurrent & LoRA adapters.

Supports all Wave 1 experimental arms from STUDY.md on a single 16 GB RTX 4090
Laptop GPU (and scales cleanly to 96 GB RTX PRO 6000):

- `s0_snapshot`: Zero-gradient analytical capture of final GDP recurrent states
  after running `SKILL.md` once through frozen Dory 2.0 4B.
- `s0`: Trainable initial recurrent states `S0` (2.16M FP32 params / 8.25 MiB).
- `o`: Trainable non-decaying readout offsets `O` (`s_offset`, 2.16M FP32 params / 8.25 MiB).
- `s0+o`: Joint `S0 + O` (4.32M FP32 params / 16.5 MiB).
- `d`: Standalone LoRA (`placement="disjoint"` targets MLP + full-attention
  projections only; `placement="all"` adds GDP projections for interference ablations).
- `o+d`: Joint `O` + layer-disjoint LoRA `D`.
- `s0+o+d`: Joint `S0 + O + D`.

Supports both top-k raw-logit KL distillation (`loss="kl"`, precomputing teacher
top-k logits once in CPU RAM under `torch.inference_mode()`) and hard-label
masked cross-entropy (`loss="ce"`). Hard-refuses any non-train record.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .catalog import TINY_ANCHOR, TINY_ANCHOR_OPENCODE
from .dory_server import load_safetensors_with_meta, render_dory_chat
from .dory_torch import (
    DORY_GDP_SITES,
    DoryTokenizer,
    DoryTorchModel,
    _GDPCache,
    fla_chunk_gdr_available,
    iter_lora_targets,
)
from .telemetry import RunTelemetryTracker

VALID_ARMS: tuple[str, ...] = ("s0_snapshot", "s0", "o", "s0+o", "d", "s0+d", "o+d", "s0+o+d")


@dataclass(frozen=True)
class DoryTrainConfig:
    arm: str
    out_path: Path
    distill_path: Path | None = None
    skill_path: Path | None = None
    teacher_cache_path: Path | None = None
    init_s0_path: Path | None = None
    loss: str = "kl"  # "kl" or "ce"
    student_mode: str = "tiny_anchor"  # "tiny_anchor" or "no_anchor"
    passes: int = 4
    epochs: int = 6
    lr: float = 2e-3
    lora_lr: float | None = None
    weight_decay: float = 0.0
    grad_accum: int = 4
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    top_k: int = 64
    kl_temp: float = 1.0
    ce_weight: float = 0.1
    max_seq_len: int = 2048
    seed: int = 421
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_placement: str = "disjoint"  # "disjoint" or "all"
    lora_scope: str = "all"  # "all", "recurrent", or "recurrent_bridge"
    snapshot_loop: str = "last"  # "last", "mean", or "first"
    grad_checkpoint: bool = True
    max_records: int = 0  # 0 = use all train records


def save_safetensors_f32(
    path: Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a standard F32 `.safetensors` file with optional string `__metadata__`."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    blobs = bytearray()
    for name in sorted(tensors.keys()):
        arr = tensors[name].detach().cpu().to(torch.float32).contiguous()
        raw = arr.numpy().tobytes()
        start = len(blobs)
        blobs.extend(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [start, len(blobs)],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(blobs))


def load_s0_init_tensors(
    path: Path,
    expected_keys: tuple[str, ...],
    expected_shape: tuple[int, int, int],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], str]:
    """Load FP32 `S0` warm-start tensors from a standalone `s0` or `bundle` safetensors file."""
    import numpy as np

    if not path.is_file():
        raise FileNotFoundError(f"Missing --init-s0 checkpoint: {path}")
    raw_map, meta = load_safetensors_with_meta(path)
    kind = meta.get("adapter_kind", "s0")
    out: dict[str, torch.Tensor] = {}
    for key in expected_keys:
        raw_key = f"s0.{key}" if (kind == "bundle" or f"s0.{key}" in raw_map) else key
        if raw_key not in raw_map:
            raise ValueError(f"Warm-start S0 checkpoint {path} missing site key {raw_key!r}")
        shape, buf = raw_map[raw_key]
        if tuple(shape) != expected_shape:
            raise ValueError(
                f"Warm-start S0 shape mismatch for {raw_key!r} in {path}: "
                f"got {tuple(shape)}, expected {expected_shape}"
            )
        arr = torch.from_numpy(np.frombuffer(buf, dtype=np.float32).reshape(shape).copy())
        out[key] = arr.to(device=device, dtype=torch.float32)
    return out, hashlib.sha256(path.read_bytes()).hexdigest()


def _load_train_records(distill_path: Path, *, max_records: int = 0) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in distill_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        split = str(rec.get("split", ""))
        if split != "train":
            raise ValueError(
                f"Refusing to train on non-train record `{rec.get('id')}` with split={split!r}"
            )
        records.append(rec)
    if not records:
        raise ValueError(f"No training records found in {distill_path}")
    if distill_path.name.startswith("distill_v3_") or any("intervention" in r for r in records):
        lock = Path(__file__).resolve().parents[1] / "scripts" / "distill_v3.lock.json"
        pack = json.loads(lock.read_text(encoding="utf-8"))["packs"].get(distill_path.name)
        if (not pack or pack["records"] != len(records)
                or pack["sha256"] != hashlib.sha256(distill_path.read_bytes()).hexdigest()):
            raise ValueError(f"Unrecognized or modified v3 pack: {distill_path}")
    if max_records > 0:
        records = records[:max_records]
    return records


def _student_messages_for_mode(messages: list[dict[str, Any]], student_mode: str) -> list[dict[str, Any]]:
    if student_mode == "tiny_anchor":
        return messages
    if student_mode == "no_anchor":
        out = [dict(m) for m in messages]
        if out and out[0].get("role") == "system":
            text = str(out[0]["content"])
            if text.startswith(TINY_ANCHOR_OPENCODE):
                out[0]["content"] = text.removeprefix(TINY_ANCHOR_OPENCODE).lstrip()
            else:
                out[0]["content"] = text.replace(TINY_ANCHOR, "Write valid, self-contained Blood code in a single ```blood code block.")
        return out
    raise ValueError(f"Unsupported student_mode: {student_mode!r}")


def _encode_example(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    target_completion: str,
    *,
    max_seq_len: int,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[int], list[int]]:
    prompt_str = render_dory_chat(messages, tools=tools, enable_thinking=False, add_generation_prompt=True)
    target_str = target_completion.strip() + "<|im_end|>\n"
    prompt_ids = list(tokenizer.encode(prompt_str))
    target_ids = list(tokenizer.encode(target_str))
    if not prompt_ids:
        raise ValueError("Rendered prompt encoded to 0 tokens")
    if not target_ids:
        raise ValueError("Rendered target_completion encoded to 0 tokens")
    if max_seq_len > 0 and len(prompt_ids) + len(target_ids) > max_seq_len:
        if tools:
            raise ValueError("Tool example exceeds rendered token budget")
        # Preserve the full prompt when possible and trim tail target tokens;
        # if prompt itself is huge, keep at least 32 target tokens.
        keep_target = max(32, max_seq_len - len(prompt_ids))
        if len(prompt_ids) + keep_target > max_seq_len:
            prompt_ids = prompt_ids[-(max_seq_len - keep_target) :]
        target_ids = target_ids[:keep_target]
    return prompt_ids, target_ids


def _precompute_teacher_topk(
    model: DoryTorchModel,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    passes: int,
    top_k: int,
    max_seq_len: int,
    chunk_size: int = 512,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Precompute frozen teacher top-k raw logits for every target token in CPU RAM.

    Uses chunked cached prefill so ~4,700-token `SKILL.md` teacher prompts fit
    comfortably inside 16 GB VRAM alongside the BF16 model weights.
    """
    device = model.device
    vocab_size = model.cfg.vocab_size
    k_eff = min(int(top_k), vocab_size)
    cached_targets: list[tuple[torch.Tensor, torch.Tensor]] = []

    with torch.inference_mode():
        model.set_loops(passes)
        for rec in records:
            prompt_str = render_dory_chat(
                rec["teacher_messages"], tools=rec.get("tools"), enable_thinking=False, add_generation_prompt=True
            )
            target_str = str(rec["target_completion"]).strip() + "<|im_end|>\n"
            t_prompt = list(tokenizer.encode(prompt_str))
            t_target = list(tokenizer.encode(target_str))
            # Match student target length truncation if student would truncate target.
            _, s_target = _encode_example(
                tokenizer,
                rec["student_messages"],
                str(rec["target_completion"]),
                max_seq_len=max_seq_len, tools=rec.get("tools"),
            )
            t_target = t_target[: len(s_target)]

            cache = model.make_cache()
            logits = None
            for i in range(0, len(t_prompt), chunk_size):
                ids = torch.tensor([t_prompt[i : i + chunk_size]], dtype=torch.long, device=device)
                logits = model(ids, passes=passes, cache=cache)
            assert logits is not None
            last_prompt_logit = logits[:, -1:, :]  # predicts t_target[0]

            if len(t_target) > 1:
                tgt_parts = [last_prompt_logit]
                tgt_in = t_target[:-1]
                for i in range(0, len(tgt_in), chunk_size):
                    ids = torch.tensor([tgt_in[i : i + chunk_size]], dtype=torch.long, device=device)
                    tgt_parts.append(model(ids, passes=passes, cache=cache))
                pred_logits = torch.cat(tgt_parts, dim=1)[0]
            else:
                pred_logits = last_prompt_logit[0]

            top_vals, top_idx = torch.topk(pred_logits.float(), k=k_eff, dim=-1)
            cached_targets.append((top_idx.to(torch.int32).cpu(), top_vals.to(torch.bfloat16).cpu()))
    return cached_targets


def capture_s0_snapshot(
    model: DoryTorchModel,
    tokenizer: Any,
    *,
    skill_text: str,
    out_path: Path,
    passes: int = 4,
    snapshot_loop: str = "last",
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Zero-gradient `S0_snapshot` baseline: run `SKILL.md` once and save final GDP states."""
    if snapshot_loop not in ("last", "mean", "first"):
        raise ValueError(f"Unsupported snapshot_loop: {snapshot_loop!r}")
    tracker = RunTelemetryTracker.start()
    prompt = render_dory_chat(
        [
            {
                "role": "system",
                "content": (
                    "You are writing valid, self-contained Blood code. Follow the Blood "
                    "language skill below carefully and reply with a single ```blood code block.\n\n"
                    + skill_text.strip()
                ),
            }
        ],
        enable_thinking=False,
        add_generation_prompt=False,
    )
    tokens = list(tokenizer.encode(prompt))
    if not tokens:
        raise ValueError("SKILL.md prompt encoded to 0 tokens")

    device = model.device
    with torch.inference_mode():
        model.set_loops(passes)
        cache = model.make_cache()
        for i in range(0, len(tokens), chunk_size):
            ids = torch.tensor([tokens[i : i + chunk_size]], dtype=torch.long, device=device)
            _ = model(ids, passes=passes, cache=cache)

    tensors: dict[str, torch.Tensor] = {}
    for site in DORY_GDP_SITES:
        if snapshot_loop == "last":
            slot = cache.slots[(site, passes - 1)]
            assert isinstance(slot, _GDPCache) and slot.state is not None
            tensors[f"p{site}"] = slot.state[0].detach().cpu().float()
        elif snapshot_loop == "first":
            slot = cache.slots[(site, 0)]
            assert isinstance(slot, _GDPCache) and slot.state is not None
            tensors[f"p{site}"] = slot.state[0].detach().cpu().float()
        else:
            states = []
            for loop_idx in range(passes):
                slot = cache.slots[(site, loop_idx)]
                assert isinstance(slot, _GDPCache) and slot.state is not None
                states.append(slot.state[0].detach().cpu().float())
            tensors[f"p{site}"] = torch.stack(states, dim=0).mean(dim=0)

    total_params = sum(t.numel() for t in tensors.values())
    save_safetensors_f32(
        out_path,
        tensors,
        metadata={
            "adapter_kind": "s0",
            "arm": "s0_snapshot",
            "passes": str(passes),
            "snapshot_loop": snapshot_loop,
            "skill_tokens": str(len(tokens)),
            "skill_sha256": hashlib.sha256(skill_text.encode("utf-8")).hexdigest(),
        },
    )
    telemetry = tracker.finish()
    meta: dict[str, Any] = {
        "arm": "s0_snapshot",
        "adapter_kind": "s0",
        "out_path": str(out_path),
        "passes": passes,
        "snapshot_loop": snapshot_loop,
        "skill_tokens": len(tokens),
        "skill_sha256": hashlib.sha256(skill_text.encode("utf-8")).hexdigest(),
        "s0_params": total_params,
        "o_params": 0,
        "lora_params": 0,
        "total_trainable_params": 0,
        "fp32_mib": round(total_params * 4 / (1024 * 1024), 3),
        "fla_chunk_gdr": fla_chunk_gdr_available(),
        "telemetry": telemetry,
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def train_dory_adapter(
    model: DoryTorchModel,
    tokenizer: Any,
    cfg: DoryTrainConfig,
) -> dict[str, Any]:
    """Train one Wave 1 Dory 2.0 adapter arm and write `.safetensors` + `.meta.json`."""
    if cfg.arm not in VALID_ARMS:
        raise ValueError(f"Unsupported arm {cfg.arm!r}; expected one of {VALID_ARMS}")
    if cfg.arm == "s0_snapshot":
        if cfg.skill_path is None or not cfg.skill_path.is_file():
            raise FileNotFoundError(f"s0_snapshot requires --skill-path (got {cfg.skill_path})")
        return capture_s0_snapshot(
            model,
            tokenizer,
            skill_text=cfg.skill_path.read_text(encoding="utf-8"),
            out_path=cfg.out_path,
            passes=cfg.passes,
            snapshot_loop=cfg.snapshot_loop,
        )

    if cfg.distill_path is None or not cfg.distill_path.is_file():
        raise FileNotFoundError(f"Training arm {cfg.arm!r} requires --distill-path (got {cfg.distill_path})")
    if cfg.loss not in ("kl", "ce"):
        raise ValueError(f"Unsupported loss {cfg.loss!r}; expected 'kl' or 'ce'")

    tracker = RunTelemetryTracker.start()
    device = model.device
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model.requires_grad_(False)
    model.eval()
    model.set_loops(cfg.passes)

    records = _load_train_records(cfg.distill_path, max_records=cfg.max_records)
    distill_sha256 = hashlib.sha256(cfg.distill_path.read_bytes()).hexdigest()

    if cfg.loss == "kl" and not all("teacher_messages" in r for r in records):
        raise ValueError(
            "loss='kl' requires Blood distillation records with 'teacher_messages'; "
            "use --loss ce for OpenCode SFT JSONL"
        )

    # Encode student sequences upfront (supports both Blood distill records and OpenCode SFT `messages`).
    student_examples: list[tuple[list[int], list[int]]] = []
    for rec in records:
        if "target_completion" in rec:
            s_msgs = _student_messages_for_mode(rec["student_messages"], cfg.student_mode)
            target_text = str(rec["target_completion"])
        elif "messages" in rec:
            raw_msgs = list(rec["messages"])
            last_asst = max((i for i, m in enumerate(raw_msgs) if m.get("role") == "assistant"), default=-1)
            if last_asst <= 0:
                raise ValueError(f"OpenCode SFT record {rec.get('uuid')!r} has no assistant target turn")
            s_msgs = raw_msgs[:last_asst]
            target_text = str(raw_msgs[last_asst].get("content") or "")
        else:
            raise ValueError("Training record must contain either 'target_completion' or 'messages'")
        student_examples.append(
            _encode_example(
                tokenizer,
                s_msgs,
                target_text,
                max_seq_len=cfg.max_seq_len, tools=rec.get("tools"),
            )
        )

    teacher_topk: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    teacher_precompute_s = 0.0
    teacher_cache_hit = False
    if cfg.loss == "kl":
        t0 = time.perf_counter()
        cache_key = {
            "family": "dory2",
            "distill_sha256": distill_sha256,
            "num_records": len(records),
            "passes": int(cfg.passes),
            "top_k": int(min(cfg.top_k, model.cfg.vocab_size)),
            "max_seq_len": int(cfg.max_seq_len),
            "vocab_size": int(model.cfg.vocab_size),
        }
        if cfg.teacher_cache_path is not None and cfg.teacher_cache_path.is_file():
            payload = torch.load(cfg.teacher_cache_path, map_location="cpu", weights_only=True)
            if payload.get("meta") != cache_key:
                raise ValueError(
                    f"Teacher cache metadata mismatch at {cfg.teacher_cache_path}: "
                    f"got {payload.get('meta')}, expected {cache_key}"
                )
            teacher_topk = list(payload["topk"])
            teacher_cache_hit = True
        else:
            teacher_topk = _precompute_teacher_topk(
                model,
                tokenizer,
                records,
                passes=cfg.passes,
                top_k=cfg.top_k,
                max_seq_len=cfg.max_seq_len,
            )
            if cfg.teacher_cache_path is not None:
                cfg.teacher_cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_cache = cfg.teacher_cache_path.with_suffix(cfg.teacher_cache_path.suffix + ".tmp")
                torch.save({"meta": cache_key, "topk": teacher_topk}, tmp_cache)
                tmp_cache.replace(cfg.teacher_cache_path)
        teacher_precompute_s = round(time.perf_counter() - t0, 3)

    # Allocate trainable parameters strictly for the requested arm.
    want_s0 = "s0" in cfg.arm.split("+")
    want_o = "o" in cfg.arm.split("+")
    want_d = "d" in cfg.arm.split("+")

    hv = model.cfg.linear_num_value_heads
    dv = model.cfg.linear_value_head_dim
    dk = model.cfg.linear_key_head_dim

    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    s0_params: dict[str, nn.Parameter] | None = None
    o_params: dict[str, nn.Parameter] | None = None
    lora_params: dict[str, tuple[nn.Parameter, nn.Parameter, float]] | None = None
    init_s0_sha256: str | None = None

    if want_s0:
        if cfg.init_s0_path is not None:
            init_tensors, init_s0_sha256 = load_s0_init_tensors(
                cfg.init_s0_path,
                tuple(f"p{site}" for site in DORY_GDP_SITES),
                (hv, dv, dk),
                device,
            )
            s0_params = {k: nn.Parameter(v) for k, v in init_tensors.items()}
        else:
            s0_params = {
                f"p{site}": nn.Parameter(torch.zeros((hv, dv, dk), device=device, dtype=torch.float32))
                for site in DORY_GDP_SITES
            }
    if want_o:
        o_params = {
            f"p{site}": nn.Parameter(torch.zeros((hv, dv, dk), device=device, dtype=torch.float32))
            for site in DORY_GDP_SITES
        }
    if want_d:
        targets = iter_lora_targets(model.cfg, placement=cfg.lora_placement, scope=cfg.lora_scope)
        scale = float(cfg.lora_alpha) / float(cfg.lora_rank)
        lora_params = {}
        for mod_key, in_f, out_f in targets:
            a_init = torch.empty((cfg.lora_rank, in_f), dtype=torch.float32)
            nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
            b_init = torch.zeros((out_f, cfg.lora_rank), dtype=torch.float32)
            lora_params[mod_key] = (
                nn.Parameter(a_init.to(device=device)),
                nn.Parameter(b_init.to(device=device)),
                scale,
            )

    param_groups: list[dict[str, Any]] = []
    state_list: list[nn.Parameter] = []
    if s0_params:
        state_list.extend(s0_params.values())
    if o_params:
        state_list.extend(o_params.values())
    if state_list:
        param_groups.append({"params": state_list, "lr": cfg.lr, "weight_decay": cfg.weight_decay})
    if lora_params:
        lora_list: list[nn.Parameter] = []
        for a, b, _ in lora_params.values():
            lora_list.extend((a, b))
        lora_lr = cfg.lora_lr if cfg.lora_lr is not None else min(cfg.lr, 2e-4)
        param_groups.append({"params": lora_list, "lr": lora_lr, "weight_decay": cfg.weight_decay})

    all_params = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups)
    steps_per_epoch = max(1, math.ceil(len(records) / max(1, cfg.grad_accum)))
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    def _lr_mult(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(step_idx - warmup_steps) / float(denom))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_mult)

    epoch_metrics: list[dict[str, Any]] = []
    global_step = 0
    for epoch in range(cfg.epochs):
        ep_t0 = time.perf_counter()
        perm = torch.randperm(len(records), generator=torch.Generator().manual_seed(cfg.seed + epoch)).tolist()
        optimizer.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        ep_kl_sum = 0.0
        ep_ce_sum = 0.0
        ep_tokens = 0
        accum_count = 0

        for idx_in_epoch, rec_idx in enumerate(perm):
            s_prompt, s_target = student_examples[rec_idx]
            full_ids = torch.tensor([s_prompt + s_target], dtype=torch.long, device=device)
            tgt_tensor = torch.tensor(s_target, dtype=torch.long, device=device)
            p_len = len(s_prompt)
            t_len = len(s_target)

            logits = model(
                full_ids,
                passes=cfg.passes,
                s0=s0_params,
                s_offset=o_params,
                lora=lora_params,
                grad_checkpoint=cfg.grad_checkpoint,
                logits_start=p_len - 1,
            )
            pred_logits = logits[0, :t_len, :].float()

            if cfg.loss == "kl":
                assert teacher_topk is not None
                top_idx_cpu, top_vals_cpu = teacher_topk[rec_idx]
                top_idx = top_idx_cpu.to(device=device, dtype=torch.long)
                top_vals = top_vals_cpu.to(device=device, dtype=torch.float32)
                s_top = pred_logits.gather(-1, top_idx)
                t_prob = F.softmax(top_vals / cfg.kl_temp, dim=-1)
                s_logp = F.log_softmax(s_top / cfg.kl_temp, dim=-1)
                kl_loss = F.kl_div(s_logp, t_prob, reduction="batchmean") * (cfg.kl_temp**2)
                ce_loss = F.cross_entropy(pred_logits, tgt_tensor)
                loss = kl_loss + (cfg.ce_weight * ce_loss if cfg.ce_weight > 0.0 else 0.0)
                ep_kl_sum += float(kl_loss.detach().item())
                ep_ce_sum += float(ce_loss.detach().item())
            else:
                ce_loss = F.cross_entropy(pred_logits, tgt_tensor)
                loss = ce_loss
                ep_ce_sum += float(ce_loss.detach().item())

            is_last = idx_in_epoch == len(perm) - 1
            denom = cfg.grad_accum if (not is_last or (idx_in_epoch + 1) % cfg.grad_accum == 0) else (
                (idx_in_epoch + 1) % cfg.grad_accum
            )
            (loss / float(max(1, denom))).backward()
            ep_loss_sum += float(loss.detach().item())
            ep_tokens += t_len
            accum_count += 1

            if accum_count >= cfg.grad_accum or is_last:
                if cfg.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(all_params, cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                global_step += 1

        n_rec = len(records)
        ep_row: dict[str, Any] = {
            "epoch": epoch + 1,
            "mean_loss": round(ep_loss_sum / n_rec, 5),
            "mean_ce": round(ep_ce_sum / n_rec, 5),
            "target_tokens": ep_tokens,
            "wall_s": round(time.perf_counter() - ep_t0, 3),
        }
        if cfg.loss == "kl":
            ep_row["mean_kl"] = round(ep_kl_sum / n_rec, 5)
        epoch_metrics.append(ep_row)

    # Serialize checkpoint in clean single-arm or bundle format.
    num_components = int(want_s0) + int(want_o) + int(want_d)
    tensors_out: dict[str, torch.Tensor] = {}
    if num_components == 1 and want_s0:
        adapter_kind = "s0"
        assert s0_params is not None
        tensors_out.update(s0_params)
    elif num_components == 1 and want_o:
        adapter_kind = "s_offset"
        assert o_params is not None
        tensors_out.update(o_params)
    elif num_components == 1 and want_d:
        adapter_kind = "lora"
        assert lora_params is not None
        for mod_key, (a, b, _) in lora_params.items():
            tensors_out[f"lora.{mod_key}.lora_A"] = a
            tensors_out[f"lora.{mod_key}.lora_B"] = b
    else:
        adapter_kind = "bundle"
        if s0_params:
            for k, v in s0_params.items():
                tensors_out[f"s0.{k}"] = v
        if o_params:
            for k, v in o_params.items():
                tensors_out[f"s_offset.{k}"] = v
        if lora_params:
            for mod_key, (a, b, _) in lora_params.items():
                tensors_out[f"lora.{mod_key}.lora_A"] = a
                tensors_out[f"lora.{mod_key}.lora_B"] = b

    st_meta = {
        "adapter_kind": adapter_kind,
        "arm": cfg.arm,
        "loss": cfg.loss,
        "passes": str(cfg.passes),
        "seed": str(cfg.seed),
        "distill_sha256": distill_sha256,
    }
    if init_s0_sha256 is not None:
        st_meta["init_s0_sha256"] = init_s0_sha256
    if want_d:
        st_meta.update(
            {
                "lora_rank": str(cfg.lora_rank),
                "lora_alpha": str(cfg.lora_alpha),
                "lora_placement": cfg.lora_placement,
                "lora_scope": cfg.lora_scope,
            }
        )
    save_safetensors_f32(cfg.out_path, tensors_out, metadata=st_meta)

    s0_n = sum(p.numel() for p in s0_params.values()) if s0_params else 0
    o_n = sum(p.numel() for p in o_params.values()) if o_params else 0
    d_n = sum(a.numel() + b.numel() for a, b, _ in lora_params.values()) if lora_params else 0
    total_n = s0_n + o_n + d_n

    cuda_mem: dict[str, Any] = {}
    if device.type == "cuda" and torch.cuda.is_available():
        mib = 1024.0 * 1024.0
        cuda_mem = {
            "device": torch.cuda.get_device_name(device),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / mib, 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / mib, 2),
        }

    telemetry = tracker.finish()
    meta: dict[str, Any] = {
        "arm": cfg.arm,
        "adapter_kind": adapter_kind,
        "out_path": str(cfg.out_path),
        "distill_path": str(cfg.distill_path),
        "distill_sha256": distill_sha256,
        "num_records": len(records),
        "loss": cfg.loss,
        "student_mode": cfg.student_mode,
        "passes": cfg.passes,
        "epochs": cfg.epochs,
        "steps": global_step,
        "lr": cfg.lr,
        "lora_lr": (cfg.lora_lr if cfg.lora_lr is not None else min(cfg.lr, 2e-4)) if want_d else None,
        "seed": cfg.seed,
        "lora_rank": cfg.lora_rank if want_d else None,
        "lora_alpha": cfg.lora_alpha if want_d else None,
        "lora_placement": cfg.lora_placement if want_d else None,
        "lora_scope": cfg.lora_scope if want_d else None,
        "s0_params": s0_n,
        "o_params": o_n,
        "lora_params": d_n,
        "total_trainable_params": total_n,
        "fp32_mib": round(total_n * 4 / (1024 * 1024), 3),
        "teacher_precompute_s": teacher_precompute_s,
        "teacher_cache_hit": teacher_cache_hit,
        "teacher_cache_path": str(cfg.teacher_cache_path) if cfg.teacher_cache_path is not None else None,
        "init_s0_path": str(cfg.init_s0_path) if (want_s0 and cfg.init_s0_path is not None) else None,
        "init_s0_sha256": init_s0_sha256,
        "fla_chunk_gdr": fla_chunk_gdr_available(),
        "cuda_memory": cuda_mem,
        "epochs_log": epoch_metrics,
        "telemetry": telemetry,
    }
    cfg.out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_and_train_dory(
    model_dir: str | Path,
    cfg: DoryTrainConfig,
    *,
    device: str | None = None,
) -> dict[str, Any]:
    """Load Dory 2.0 weights + tokenizer from `model_dir` and run `train_dory_adapter`."""
    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(resolved)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    folder = Path(model_dir)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(repo_id=str(model_dir)))
    tokenizer = DoryTokenizer(folder)
    model = DoryTorchModel.from_folder(folder, device=dev, dtype=dtype)
    return train_dory_adapter(model, tokenizer, cfg)
