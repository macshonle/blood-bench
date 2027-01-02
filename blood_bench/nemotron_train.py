"""Self-contained MIT Wave 2 trainer for Nemotron 3 Nano (`NemotronH` Mamba-2 + MoE + Attention).

Mirrors `blood_bench.dory_train` on top of `blood_bench.nemotron_hooks`,
supporting both:
- `TinyNemotronMamba2Model` for fast, deterministic local verification, and
- Live Hugging Face `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`
  (`NemotronHForCausalLM`, 23 Mamba-2 sites = 12.06M FP32 params / 46.00 MiB per
  `S0` or `O` state adapter) on a 96 GB RTX PRO 6000.

Supported Wave 2 arms:
- `s0_snapshot`: Zero-gradient capture of final Mamba-2 SSM states after running
  `SKILL.md` once through the frozen model.
- `s0`: Trainable initial Mamba-2 SSM states `S0`.
- `o`: Trainable non-decaying Mamba-2 readout offsets `O` (`s_offset`).
- `s0+o`: Joint `S0 + O`.
- `d`: Standalone LoRA. With `placement="disjoint"`, `D` targets attention and
  shared MoE/MLP `nn.Linear` projections. This keeps the parameter-matched
  12.06M `D` arm on layers active on every token,
  excluding the fused 3D routed-expert parameters in Hugging Face Transformers 5.x.
  `placement="all"` adds Mamba-2 `in_proj`/`out_proj` for overlap ablations.
- `s0+d`: Joint `S0` + layer-disjoint LoRA `D`.
- `o+d`: Joint `O` + layer-disjoint LoRA `D`.
- `s0+o+d`: Joint `S0 + O + D`.

The `o`, `d` and `o+d` arms can condition the student on a frozen S0. The
output records the seed checkpoint's path and hash and stores only trained tensors.

Accepts both Blood distillation JSONL (`teacher_messages`/`student_messages`/
`target_completion`, supporting top-k raw-logit KL or CE) and OpenCode SFT JSONL
from `blood-bench export-opencode-sft` (`messages`, masked CE on each assistant turn).
Hard-refuses any record where `split != "train"`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .dory_server import render_dory_chat
from .dory_train import (
    _TEACHER_CHUNK_SIZE,
    VALID_ARMS,
    _load_train_records,
    _student_messages_for_mode,
    _teacher_prefix_groups,
    _teacher_prefix_length,
    load_s0_init_tensors,
    save_safetensors_f32,
)
from .nemotron_hooks import (
    NemotronHybridCache,
    NemotronStateAdapter,
    TinyNemotronMamba2Model,
    discover_mamba2_sites,
    iter_nemotron_lora_targets,
)
from .nemotron_state import forward_logits as _forward_logits
from .telemetry import RunTelemetryTracker
from .supervision import encode_text, render_chat_template, supervised_turns
from .training_checks import (
    Example,
    apply_teacher_manual,
    check_and_clip_gradients,
    s0_training_stats,
    teacher_targets,
    training_metadata,
    validate_s0_options,
    validate_teacher_manual,
    window_size,
)


@dataclass(frozen=True)
class NemotronTrainConfig:
    arm: str
    out_path: Path
    distill_path: Path | None = None
    skill_path: Path | None = None
    teacher_cache_path: Path | None = None
    init_s0_path: Path | None = None
    loss: str = "kl"  # "kl" or "ce"
    student_mode: str = "tiny_anchor"  # "tiny_anchor" or "no_anchor"
    epochs: int = 4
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
    grad_checkpoint: bool = True
    max_records: int = 0  # 0 = use all train records
    frozen_s0_path: Path | None = None
    teacher_manual_path: Path | None = None


def _resolve_submodule(root: nn.Module, dotted: str) -> nn.Module:
    cur: nn.Module = root
    for part in dotted.split("."):
        if part.isdigit():
            cur = cur[int(part)]  # type: ignore[index]
        else:
            cur = getattr(cur, part)
    return cur


def _attach_lora_hooks(
    model: nn.Module,
    lora_params: dict[str, tuple[nn.Parameter, nn.Parameter, float]],
) -> ExitStack:
    """Attach non-invasive forward hooks for LoRA adapters `(A, B, scale)`."""
    stack = ExitStack()
    base = model
    if not hasattr(model, "layers"):
        base = getattr(model, "backbone", None) or getattr(model, "model", model)

    for mod_key, (a_param, b_param, scale) in lora_params.items():
        mod = _resolve_submodule(base, mod_key)

        def _make_hook(a: nn.Parameter, b: nn.Parameter, s: float):
            def _hook(_m: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
                x = args[0]
                delta = ((x.float() @ a.t()) @ b.t()) * s
                return output + delta.to(output.dtype)

            return _hook

        handle = mod.register_forward_hook(_make_hook(a_param, b_param, scale))
        stack.callback(handle.remove)
    return stack


def _encode_messages_and_target(
    tokenizer: Any,
    rec: dict[str, Any],
    *,
    student_mode: str,
    max_seq_len: int,
    for_teacher: bool = False,
) -> tuple[list[int], list[int]]:
    """Encode either a Blood distillation record or an OpenCode SFT record."""
    if "target_completion" in rec:
        msgs = rec["teacher_messages"] if for_teacher else _student_messages_for_mode(rec["student_messages"], student_mode)
        target_text = str(rec["target_completion"]).strip()
    elif "messages" in rec:
        turns = supervised_turns(tokenizer, rec, max_seq_len=max_seq_len)
        if len(turns) != 1:
            raise ValueError("Use supervised_turns for multi-turn SFT")
        return turns[0]
    else:
        raise ValueError("Training record must contain either 'target_completion' or 'messages'")

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        prompt_str = render_chat_template(tokenizer, msgs, tools=rec.get("tools"), add_generation_prompt=True)
        eos = getattr(tokenizer, "eos_token", "") or ""
        target_str = target_text + eos
    else:
        prompt_str = render_dory_chat(msgs, tools=rec.get("tools"), enable_thinking=False, add_generation_prompt=True)
        target_str = target_text + "<|im_end|>\n"

    prompt_ids = encode_text(tokenizer, prompt_str)
    target_ids = encode_text(tokenizer, target_str)
    if not prompt_ids:
        raise ValueError("Prompt encoded to 0 tokens")
    if not target_ids:
        raise ValueError("Target encoded to 0 tokens")
    if max_seq_len > 0 and len(prompt_ids) + len(target_ids) > max_seq_len:
        raise ValueError("Example exceeds rendered token budget. Increase max_seq_len or re-export.")
    return prompt_ids, target_ids


def _make_nemotron_teacher_cache(model: nn.Module) -> Any | None:
    """Allocate a fresh hybrid cache for shared teacher-prefix prefill when supported."""
    if isinstance(model, TinyNemotronMamba2Model):
        return model.make_cache()
    backbone = getattr(model, "backbone", None)
    if isinstance(backbone, TinyNemotronMamba2Model):
        return backbone.make_cache()
    config = getattr(model, "config", None)
    if config is None:
        return None
    try:
        from transformers import DynamicCache
    except ImportError:
        return None
    try:
        cache = DynamicCache(config=config)
    except TypeError:
        return None
    if hasattr(cache, "get_recurrent_state") or hasattr(cache, "ssm_states"):
        return cache
    return None


def _clone_nemotron_cache(cache: Any, device: torch.device, pin_memory: bool = False) -> Any:
    """Deep-clone every tensor inside a Nemotron hybrid cache onto `device`."""
    pin = pin_memory and device.type == "cpu" and torch.cuda.is_available()

    def copy_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if pin:
            return torch.empty_like(tensor, device=device, pin_memory=True).copy_(tensor)
        return tensor.to(device=device, copy=True, non_blocking=device.type == "cuda")

    if isinstance(cache, NemotronHybridCache):
        cloned = NemotronHybridCache(len(cache.ssm_states))
        for attr in ("conv_states", "ssm_states", "key_cache", "value_cache"):
            src_list = getattr(cache, attr)
            setattr(cloned, attr, [copy_tensor(t) if t is not None else None for t in src_list])
        return cloned

    memo: dict[int, Any] = {}

    def clone_obj(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
            return obj
        if isinstance(obj, torch.Tensor):
            return copy_tensor(obj)
        if isinstance(obj, nn.Module):
            return obj
        cls_name = type(obj).__name__
        if cls_name.endswith("Config"):
            return obj
        obj_id = id(obj)
        if obj_id in memo:
            return memo[obj_id]
        if isinstance(obj, list):
            out_list: list[Any] = []
            memo[obj_id] = out_list
            out_list.extend(clone_obj(v) for v in obj)
            return out_list
        if isinstance(obj, tuple):
            out_tuple = tuple(clone_obj(v) for v in obj)
            memo[obj_id] = out_tuple
            return out_tuple
        if isinstance(obj, dict):
            out_dict: dict[Any, Any] = {}
            memo[obj_id] = out_dict
            for k, v in obj.items():
                out_dict[k] = clone_obj(v)
            return out_dict
        slots = [
            s
            for cls in type(obj).__mro__
            for s in (
                (cls.__slots__,) if isinstance(getattr(cls, "__slots__", ()), str) else getattr(cls, "__slots__", ())
            )
            if s not in ("__dict__", "__weakref__")
        ]
        if hasattr(obj, "__dict__") or slots:
            dup = copy.copy(obj)
            memo[obj_id] = dup
            if hasattr(obj, "__dict__"):
                for k, v in list(vars(obj).items()):
                    setattr(dup, k, clone_obj(v))
            for s in slots:
                if hasattr(obj, s):
                    setattr(dup, s, clone_obj(getattr(obj, s)))
            return dup
        return obj

    return clone_obj(cache)


def _precompute_nemotron_teacher_topk(
    model: nn.Module,
    examples: list[Example],
    *,
    top_k: int,
    chunk_size: int = _TEACHER_CHUNK_SIZE,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Precompute frozen teacher top-k raw logits for every target token in CPU RAM.

    Mirrors `dory_train._precompute_teacher_topk`: groups prompts by their first
    reusable chunk, prefills each shared guide prefix once into a hybrid cache
    (offloaded to pinned host RAM on CUDA), and reduces target logits in chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    device = next(model.parameters()).device
    is_tiny = isinstance(model, TinyNemotronMamba2Model) or isinstance(
        getattr(model, "backbone", None), TinyNemotronMamba2Model
    )
    cached_targets: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def prefill_prompt(prompt: list[int], cache: Any) -> torch.Tensor:
        logits = None
        for i in range(0, len(prompt), chunk_size):
            ids = torch.tensor([prompt[i : i + chunk_size]], dtype=torch.long, device=device)
            logits = _forward_logits(model, ids, cache=cache, logits_to_keep=1)
        assert logits is not None
        return logits[0]

    with torch.inference_mode():
        for group in _teacher_prefix_groups(examples, chunk_size):
            common_len = _teacher_prefix_length([examples[idx] for idx in group])
            common_len -= common_len % chunk_size
            base = None
            if common_len:
                candidate = _make_nemotron_teacher_cache(model)
                if candidate is not None:
                    prefill_prompt(examples[group[0]][0][:common_len], candidate)
                    base = (
                        _clone_nemotron_cache(candidate, torch.device("cpu"), pin_memory=True)
                        if device.type == "cuda"
                        else candidate
                    )
                    if device.type == "cuda":
                        del candidate

            for idx in group:
                t_prompt, t_target = examples[idx]
                short_unshared = base is None and not is_tiny and (len(t_prompt) + len(t_target) - 1 <= chunk_size)
                cache = None if short_unshared else (
                    _make_nemotron_teacher_cache(model) if base is None else _clone_nemotron_cache(base, device)
                )
                if cache is None:
                    # Short unshared example or model without recurrent cache: project only target positions.
                    ids = torch.tensor([t_prompt + t_target[:-1]], dtype=torch.long, device=device)
                    pred_logits = _forward_logits(model, ids, logits_to_keep=len(t_target))[0]
                    k_eff = min(int(top_k), int(pred_logits.shape[-1]))
                    top_vals, top_idx = torch.topk(pred_logits.float(), k=k_eff, dim=-1)
                    cached_targets[idx] = (top_idx.to(torch.int32).cpu(), top_vals.to(torch.bfloat16).cpu())
                    continue

                last_prompt_logit = prefill_prompt(t_prompt[common_len:], cache)
                k_eff = min(int(top_k), int(last_prompt_logit.shape[-1]))
                parts = [torch.topk(last_prompt_logit.float(), k=k_eff, dim=-1)]
                tgt_in = t_target[:-1]
                for i in range(0, len(tgt_in), chunk_size):
                    ids = torch.tensor([tgt_in[i : i + chunk_size]], dtype=torch.long, device=device)
                    logits = _forward_logits(model, ids, cache=cache)[0]
                    parts.append(torch.topk(logits.float(), k=k_eff, dim=-1))
                    del logits
                vals, indices = zip(*parts)
                cached_targets[idx] = (torch.cat(indices).int().cpu(), torch.cat(vals).bfloat16().cpu())
                del cache
            del base
    return [cached_targets[i] for i in range(len(examples))]


def capture_nemotron_s0_snapshot(
    model: nn.Module,
    tokenizer: Any,
    *,
    skill_text: str,
    out_path: Path,
    chunk_size: int = 512,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Zero-gradient `S0_snapshot` baseline: run `SKILL.md` once and save final Mamba-2 SSM states."""
    from .catalog import check_records_eval_overlap

    if check_records_eval_overlap([("snapshot", skill_text)]):
        raise ValueError("Snapshot guide overlaps held-out material")
    tracker = RunTelemetryTracker.start()
    sites = discover_mamba2_sites(model)
    if not sites:
        raise ValueError("No Mamba-2 sites discovered on model")

    msgs = [
        {
            "role": "system",
            "content": (
                "You are writing valid, self-contained Blood code. Follow the Blood "
                "language skill below carefully and reply with a single ```blood code block.\n\n"
                + skill_text.strip()
            ),
        }
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        prompt = render_chat_template(tokenizer, msgs, add_generation_prompt=False)
    else:
        prompt = render_dory_chat(msgs, enable_thinking=False, add_generation_prompt=False)
    tokens = list(tokenizer.encode(prompt))
    if not tokens:
        raise ValueError("SKILL.md prompt encoded to 0 tokens")

    device = next(model.parameters()).device
    tensors: dict[str, torch.Tensor] = {}

    with torch.inference_mode():
        cp = _make_nemotron_teacher_cache(model)
        if cp is not None:
            for i in range(0, len(tokens), chunk_size):
                ids = torch.tensor([tokens[i : i + chunk_size]], dtype=torch.long, device=device)
                _ = _forward_logits(model, ids, cache=cp, logits_to_keep=1)
        else:
            ids = torch.tensor([tokens], dtype=torch.long, device=device)
            out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            cp = next((getattr(out, k) for k in ("cache", "cache_params", "past_key_values")
                       if getattr(out, k, None) is not None), None)
        for s in sites:
            if callable(getattr(cp, "get_recurrent_state", None)):
                st = cp.get_recurrent_state(s.layer_idx)
            elif hasattr(cp, "ssm_states"):
                st = cp.ssm_states[s.layer_idx]
            else:
                raise NotImplementedError("HF NemotronH did not expose recurrent states")
            if st is None or tuple(st.shape[1:]) != s.shape:
                raise ValueError(f"Invalid snapshot at {s.key}")
            tensors[s.key] = st[0].detach().cpu().float()

    total_params = sum(t.numel() for t in tensors.values())
    save_safetensors_f32(
        out_path,
        tensors,
        metadata={
            "family": "nemotron_h_mamba2",
            "adapter_kind": "s0",
            "arm": "s0_snapshot",
            "num_sites": str(len(sites)),
            "skill_tokens": str(len(tokens)),
            "skill_sha256": hashlib.sha256(skill_text.encode("utf-8")).hexdigest(),
        },
    )
    telemetry = tracker.finish()
    meta: dict[str, Any] = {
        "family": "nemotron_h_mamba2",
        "arm": "s0_snapshot",
        "adapter_kind": "s0",
        "model_dir": str(model_dir) if model_dir is not None else None,
        "out_path": str(out_path),
        "num_sites": len(sites),
        "skill_tokens": len(tokens),
        "skill_sha256": hashlib.sha256(skill_text.encode("utf-8")).hexdigest(),
        "s0_params": total_params,
        "o_params": 0,
        "lora_params": 0,
        "total_trainable_params": 0,
        "fp32_mib": round(total_params * 4 / (1024 * 1024), 3),
        "telemetry": telemetry,
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def train_nemotron_adapter(
    model: nn.Module,
    tokenizer: Any,
    cfg: NemotronTrainConfig,
    *,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train one Wave 2 Nemotron 3 Nano adapter arm and write `.safetensors` + `.meta.json`."""
    validate_s0_options(cfg.arm, cfg.init_s0_path, cfg.frozen_s0_path, cfg.out_path)
    validate_teacher_manual(cfg.arm, cfg.loss, cfg.teacher_manual_path)
    if cfg.grad_accum < 1:
        raise ValueError("grad_accum must be positive")
    if cfg.arm not in VALID_ARMS:
        raise ValueError(f"Unsupported arm {cfg.arm!r}; expected one of {VALID_ARMS}")
    if cfg.arm == "s0_snapshot":
        if cfg.skill_path is None or not cfg.skill_path.is_file():
            raise FileNotFoundError(f"s0_snapshot requires --skill-path (got {cfg.skill_path})")
        return capture_nemotron_s0_snapshot(
            model,
            tokenizer,
            skill_text=cfg.skill_path.read_text(encoding="utf-8"),
            out_path=cfg.out_path,
            model_dir=model_dir,
        )

    if cfg.distill_path is None or not cfg.distill_path.is_file():
        raise FileNotFoundError(f"Training arm {cfg.arm!r} requires --distill-path (got {cfg.distill_path})")
    if cfg.loss not in ("kl", "ce"):
        raise ValueError(f"Unsupported loss {cfg.loss!r}; expected 'kl' or 'ce'")

    tracker = RunTelemetryTracker.start()
    device = next(model.parameters()).device
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model.requires_grad_(False)
    model.eval()

    records = _load_train_records(cfg.distill_path, max_records=cfg.max_records)
    distill_sha256 = hashlib.sha256(cfg.distill_path.read_bytes()).hexdigest()
    records, manual_meta = apply_teacher_manual(records, cfg.teacher_manual_path)

    if cfg.loss == "kl" and not all("teacher_messages" in r for r in records):
        raise ValueError("loss='kl' requires Blood distillation records with 'teacher_messages'; use --loss ce for OpenCode SFT JSONL")

    parts = cfg.arm.split("+")
    want_s0 = "s0" in parts
    want_o = "o" in parts
    want_d = "d" in parts
    sites = discover_mamba2_sites(model)
    if (want_s0 or want_o or cfg.frozen_s0_path is not None) and not sites:
        raise ValueError("No supported Mamba-2 sites for state training")

    # Keep fixed seeds outside the trainable adapter and the teacher forward.
    frozen_s0 = None
    frozen_meta = {}
    if cfg.frozen_s0_path is not None:
        frozen_s0, digest = load_s0_init_tensors(
            cfg.frozen_s0_path, tuple(s.key for s in sites), sites[0].shape, device, option="--frozen-s0",
        )
        frozen_meta = {"frozen_s0_path": str(cfg.frozen_s0_path), "frozen_s0_sha256": digest}

    student_examples = []
    for rec in records:
        if "target_completion" in rec:
            student_examples.append(_encode_messages_and_target(
                tokenizer, rec, student_mode=cfg.student_mode, max_seq_len=cfg.max_seq_len
            ))
        else:
            student_examples.extend(supervised_turns(tokenizer, rec, max_seq_len=cfg.max_seq_len))

    teacher_topk: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    teacher_precompute_s = 0.0
    teacher_cache_hit = False
    if cfg.loss == "kl":
        t0 = time.perf_counter()
        teacher_examples = [
            _encode_messages_and_target(tokenizer, rec, student_mode=cfg.student_mode,
                                        max_seq_len=0, for_teacher=True) for rec in records
        ]
        teacher_topk, teacher_cache_hit = teacher_targets(
            model=model, tokenizer=tokenizer, cfg=cfg, family="nemotron_h_mamba2", pack_sha256=distill_sha256,
            teacher=teacher_examples, student=student_examples,
            teacher_manual_sha256=manual_meta.get("teacher_manual_sha256"),
            prefill_chunk_size=_TEACHER_CHUNK_SIZE,
            compute=lambda: _precompute_nemotron_teacher_topk(model, teacher_examples, top_k=cfg.top_k),
        )
        teacher_precompute_s = round(time.perf_counter() - t0, 3)

    state_adapter: NemotronStateAdapter | None = None
    init_tensors = None
    init_s0_sha256: str | None = None
    if want_s0 or want_o:
        state_adapter = NemotronStateAdapter(sites, use_s0=want_s0, use_o=want_o, device=device)
        if want_s0 and cfg.init_s0_path is not None:
            init_tensors, init_s0_sha256 = load_s0_init_tensors(
                cfg.init_s0_path,
                tuple(s.key for s in sites),
                sites[0].shape,
                torch.device("cpu"),
            )
            with torch.no_grad():
                for k, v in init_tensors.items():
                    state_adapter.s0[k].copy_(v)

    trainable_s0 = state_adapter.s0_dict if state_adapter is not None else None
    student_s0 = trainable_s0 if want_s0 else frozen_s0

    lora_params: dict[str, tuple[nn.Parameter, nn.Parameter, float]] | None = None
    if want_d:
        base = model if hasattr(model, "layers") else (getattr(model, "backbone", None) or getattr(model, "model", model))
        targets = iter_nemotron_lora_targets(model, placement=cfg.lora_placement)
        scale = float(cfg.lora_alpha) / float(cfg.lora_rank)
        gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        lora_params = {}
        for mod_key in targets:
            mod = _resolve_submodule(base, mod_key)
            assert isinstance(mod, nn.Linear)
            a_init = torch.empty((cfg.lora_rank, mod.in_features), dtype=torch.float32)
            nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
            b_init = torch.zeros((mod.out_features, cfg.lora_rank), dtype=torch.float32)
            lora_params[mod_key] = (
                nn.Parameter(a_init.to(device=device)),
                nn.Parameter(b_init.to(device=device)),
                scale,
            )

    param_groups: list[dict[str, Any]] = []
    if state_adapter is not None:
        param_groups.append(
            {"params": list(state_adapter.parameters()), "lr": cfg.lr, "weight_decay": cfg.weight_decay}
        )
    if lora_params:
        lora_list = [p for a, b, _ in lora_params.values() for p in (a, b)]
        lora_lr = cfg.lora_lr if cfg.lora_lr is not None else min(cfg.lr, 2e-4)
        param_groups.append({"params": lora_list, "lr": lora_lr, "weight_decay": cfg.weight_decay})

    all_params = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups)
    steps_per_epoch = max(1, math.ceil(len(student_examples) / max(1, cfg.grad_accum)))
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
    shuffle_gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    use_grad_ckpt = False
    with ExitStack() as train_stack:
        if cfg.grad_checkpoint:
            if hasattr(model, "activation_checkpointing_enable"):
                model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
                use_grad_ckpt = True
            elif hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                use_grad_ckpt = True
            if use_grad_ckpt:
                model.train()
                train_stack.callback(model.eval)
                if hasattr(model, "activation_checkpointing_disable"):
                    train_stack.callback(model.activation_checkpointing_disable)
                elif hasattr(model, "gradient_checkpointing_disable"):
                    train_stack.callback(model.gradient_checkpointing_disable)
        if lora_params:
            train_stack.enter_context(_attach_lora_hooks(model, lora_params))
        for epoch in range(cfg.epochs):
            ep_t0 = time.perf_counter()
            perm = torch.randperm(len(student_examples), generator=shuffle_gen).tolist()
            optimizer.zero_grad(set_to_none=True)
            ep_loss_sum = 0.0
            ep_kl_sum = 0.0
            ep_ce_sum = 0.0
            ep_tokens = 0
            accum_count = 0

            for idx_in_epoch, rec_idx in enumerate(perm):
                s_prompt, s_target = student_examples[rec_idx]
                full_ids = torch.tensor([s_prompt + s_target[:-1]], dtype=torch.long, device=device)
                tgt_tensor = torch.tensor(s_target, dtype=torch.long, device=device)
                t_len = len(s_target)

                logits = _forward_logits(
                    model,
                    full_ids,
                    s0=student_s0,
                    s_offset=state_adapter.o_dict if state_adapter is not None else None,
                    logits_to_keep=t_len,
                )
                pred_logits = logits[0].float()
                assert pred_logits.shape[0] == t_len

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
                denom = window_size(idx_in_epoch, len(perm), cfg.grad_accum)
                (loss / denom).backward()
                ep_loss_sum += float(loss.detach().item())
                ep_tokens += t_len
                accum_count += 1

                if accum_count >= cfg.grad_accum or is_last:
                    if global_step == 0 and state_adapter is not None:
                        for key, param in state_adapter.named_parameters():
                            if (param.grad is None or not torch.isfinite(param.grad).all()
                                    or not torch.count_nonzero(param.grad)):
                                raise ValueError(f"Missing, zero or invalid first state gradient at {key}")
                    check_and_clip_gradients(all_params, cfg.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_count = 0
                    global_step += 1

            n_rec = len(student_examples)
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

    # Serialize checkpoint.
    num_components = int(want_s0) + int(want_o) + int(want_d)
    tensors_out: dict[str, torch.Tensor] = {}
    if num_components == 1 and want_s0:
        adapter_kind = "s0"
        assert state_adapter is not None and state_adapter.s0_dict is not None
        tensors_out.update(state_adapter.s0_dict)
    elif num_components == 1 and want_o:
        adapter_kind = "s_offset"
        assert state_adapter is not None and state_adapter.o_dict is not None
        tensors_out.update(state_adapter.o_dict)
    elif num_components == 1 and want_d:
        adapter_kind = "lora"
        assert lora_params is not None
        for mod_key, (a, b, _) in lora_params.items():
            tensors_out[f"lora.{mod_key}.lora_A"] = a
            tensors_out[f"lora.{mod_key}.lora_B"] = b
    else:
        adapter_kind = "bundle"
        if state_adapter is not None and state_adapter.s0_dict:
            for k, v in state_adapter.s0_dict.items():
                tensors_out[f"s0.{k}"] = v
        if state_adapter is not None and state_adapter.o_dict:
            for k, v in state_adapter.o_dict.items():
                tensors_out[f"s_offset.{k}"] = v
        if lora_params:
            for mod_key, (a, b, _) in lora_params.items():
                tensors_out[f"lora.{mod_key}.lora_A"] = a
                tensors_out[f"lora.{mod_key}.lora_B"] = b

    st_meta = {
        "family": "nemotron_h_mamba2",
        "adapter_kind": adapter_kind,
        "arm": cfg.arm,
        "num_sites": str(len(sites)),
        "loss": cfg.loss,
        "seed": str(cfg.seed),
        "distill_sha256": distill_sha256,
        **manual_meta,
        **frozen_meta,
    }
    if init_s0_sha256 is not None:
        st_meta["init_s0_sha256"] = init_s0_sha256
    if want_d:
        st_meta.update(
            {
                "lora_rank": str(cfg.lora_rank),
                "lora_alpha": str(cfg.lora_alpha),
                "lora_placement": cfg.lora_placement,
            }
        )
    state_stats = s0_training_stats(trainable_s0, init_tensors) if trainable_s0 is not None else {}
    save_safetensors_f32(cfg.out_path, tensors_out, metadata=st_meta)

    s0_n = sum(p.numel() for p in state_adapter.s0.values()) if (state_adapter and want_s0) else 0
    o_n = sum(p.numel() for p in state_adapter.s_offset.values()) if (state_adapter and want_o) else 0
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
        "family": "nemotron_h_mamba2",
        "arm": cfg.arm,
        "adapter_kind": adapter_kind,
        "out_path": str(cfg.out_path),
        "distill_path": str(cfg.distill_path),
        "distill_sha256": distill_sha256,
        "num_sites": len(sites),
        "supervised_turns": len(student_examples),
        "num_records": len(records),
        **training_metadata(cfg, model_dir),
        "loss": cfg.loss,
        "student_mode": cfg.student_mode,
        "epochs": cfg.epochs,
        "steps": global_step,
        "lr": cfg.lr,
        "lora_lr": (cfg.lora_lr if cfg.lora_lr is not None else min(cfg.lr, 2e-4)) if want_d else None,
        "seed": cfg.seed,
        "lora_rank": cfg.lora_rank if want_d else None,
        "lora_alpha": cfg.lora_alpha if want_d else None,
        "lora_placement": cfg.lora_placement if want_d else None,
        "grad_checkpoint": use_grad_ckpt,
        "s0_params": s0_n,
        "o_params": o_n,
        "lora_params": d_n,
        "total_trainable_params": total_n,
        "fp32_mib": round(total_n * 4 / (1024 * 1024), 3),
        "teacher_precompute_s": teacher_precompute_s,
        "teacher_cache_hit": teacher_cache_hit,
        **manual_meta,
        "teacher_cache_path": str(cfg.teacher_cache_path) if cfg.teacher_cache_path is not None else None,
        "init_s0_path": str(cfg.init_s0_path) if (want_s0 and cfg.init_s0_path is not None) else None,
        "init_s0_sha256": init_s0_sha256,
        **frozen_meta,
        **state_stats,
        "cuda_memory": cuda_mem,
        "epochs_log": epoch_metrics,
        "telemetry": telemetry,
    }
    cfg.out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_and_train_nemotron(
    model_dir: str | Path,
    cfg: NemotronTrainConfig,
    *,
    device: str | None = None,
) -> dict[str, Any]:
    """Load HF `NemotronHForCausalLM` + tokenizer from `model_dir` and run `train_nemotron_adapter`."""
    validate_s0_options(cfg.arm, cfg.init_s0_path, cfg.frozen_s0_path, cfg.out_path)
    validate_teacher_manual(cfg.arm, cfg.loss, cfg.teacher_manual_path)
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(resolved)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=dtype,
        trust_remote_code=False,
    ).to(dev)
    return train_nemotron_adapter(model, tokenizer, cfg, model_dir=model_dir)
