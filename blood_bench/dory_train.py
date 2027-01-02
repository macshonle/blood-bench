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
- `s0+d`: Joint `S0` + layer-disjoint LoRA `D`.
- `o+d`: Joint `O` + layer-disjoint LoRA `D`.
- `s0+o+d`: Joint `S0 + O + D`.

The `o`, `d` and `o+d` arms can condition the student on a frozen S0. The
output records the seed checkpoint's path and hash and stores only trained tensors.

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
    DoryCache,
    DoryTokenizer,
    DoryTorchModel,
    _GDPCache,
    _KVCache,
    fla_chunk_gdr_available,
    iter_lora_targets,
)
from .telemetry import RunTelemetryTracker
from .supervision import encode_text, supervised_turns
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

VALID_ARMS: tuple[str, ...] = ("s0_snapshot", "s0", "o", "s0+o", "d", "s0+d", "o+d", "s0+o+d")
_PRELUDE_CACHE_LIMIT_BYTES = 2 * 1024**3
_MIN_TEACHER_PREFIX = 64
_TEACHER_CHUNK_SIZE = 512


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
    frozen_s0_path: Path | None = None
    teacher_manual_path: Path | None = None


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
        if not torch.isfinite(arr).all():
            raise ValueError(f"Non-finite checkpoint tensor: {name}")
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
    *,
    option: str = "--init-s0",
) -> tuple[dict[str, torch.Tensor], str]:
    """Load FP32 S0 tensors from a standalone s0 or bundle safetensors file."""
    import numpy as np

    if not path.is_file():
        raise FileNotFoundError(f"Missing {option} checkpoint: {path}")
    raw_map, meta = load_safetensors_with_meta(path)
    kind = meta.get("adapter_kind")
    if kind not in ("s0", "bundle"):
        raise ValueError(f"{option} requires s0, found {kind!r} in {path}")
    family = "nemotron_h_mamba2" if expected_keys[0].startswith("m") else "dory2"
    if meta.get("family", family) != family:
        raise ValueError(f"{option} model family mismatch for {path}")
    found = {k.removeprefix("s0.") for k in raw_map if k.startswith("s0.") or kind == "s0"}
    if found != set(expected_keys):
        raise ValueError(f"{option} missing or unexpected site keys in {path}")
    out: dict[str, torch.Tensor] = {}
    for key in expected_keys:
        raw_key = f"s0.{key}" if (kind == "bundle" or f"s0.{key}" in raw_map) else key
        if raw_key not in raw_map:
            raise ValueError(f"{option} checkpoint {path} missing site key {raw_key!r}")
        shape, buf = raw_map[raw_key]
        if tuple(shape) != expected_shape:
            raise ValueError(
                f"{option} shape mismatch for {raw_key!r} in {path}: "
                f"got {tuple(shape)}, expected {expected_shape}"
            )
        arr = torch.from_numpy(np.frombuffer(buf, dtype=np.float32).reshape(shape).copy())
        if not torch.isfinite(arr).all():
            raise ValueError(f"{option} non-finite S0 at {raw_key!r} in {path}")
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
    prompt_ids = encode_text(tokenizer, prompt_str)
    target_ids = encode_text(tokenizer, target_str)
    if not prompt_ids:
        raise ValueError("Rendered prompt encoded to 0 tokens")
    if not target_ids:
        raise ValueError("Rendered target_completion encoded to 0 tokens")
    if max_seq_len > 0 and len(prompt_ids) + len(target_ids) > max_seq_len:
        raise ValueError("Example exceeds rendered token budget. Increase max_seq_len or re-export.")
    return prompt_ids, target_ids


def _precompute_student_prelude(
    model: DoryTorchModel, examples: list[Example], num_layers: int,
) -> list[torch.Tensor] | None:
    """Cache the complete frozen student prefix for each unpadded training sequence."""
    if not num_layers:
        return None
    tokens = sum(len(prompt) + len(target) for prompt, target in examples)
    total_bytes = tokens * model.cfg.hidden_size * model.embed_tokens.weight.element_size()
    if total_bytes > _PRELUDE_CACHE_LIMIT_BYTES:
        return None

    cached = []
    for prompt, target in examples:
        with torch.inference_mode():
            ids = torch.tensor([prompt + target], device=model.device, dtype=torch.long)
            hidden = model.encode_prelude(ids, num_layers)
        # Copy outside inference mode so autograd can save this input, even on CPU.
        cached.append(hidden.to("cpu", copy=True))
    return cached


def _teacher_prefix_length(examples: list[Example]) -> int:
    """Reserve each last prompt token for the first target prediction."""
    if len(examples) < 2:
        return 0
    prompts = [prompt for prompt, _ in examples]
    length = min(map(len, prompts)) - 1
    # All prompts share exactly the common prefix of the lexicographic extremes.
    first, last = min(prompts), max(prompts)
    for i in range(length):
        if first[i] != last[i]:
            length = i
            break
    return length if length >= _MIN_TEACHER_PREFIX else 0


def _teacher_prefix_groups(examples: list[Example], chunk_size: int) -> list[list[int]]:
    """Bucket by the first reusable chunk, leaving short prompts independent."""
    minimum = max(_MIN_TEACHER_PREFIX, chunk_size)
    groups: dict[tuple[int, ...], list[int]] = {}
    for idx, (prompt, _) in enumerate(examples):
        key = tuple(prompt[:minimum]) if len(prompt) > minimum else ()
        groups.setdefault(key, []).append(idx)
    return list(groups.values())


def _clone_teacher_cache(cache: DoryCache, device: torch.device, pin_memory: bool = False) -> DoryCache:
    """Copy every populated loop slot, including only the live convolution tail."""
    pin = pin_memory and device.type == "cpu" and torch.cuda.is_available()

    def copy_tensor(tensor: torch.Tensor | None) -> torch.Tensor:
        assert tensor is not None
        if pin:
            # Offload directly into pinned storage. Finish the copy before reusing the host cache.
            return torch.empty_like(tensor, device=device, pin_memory=True).copy_(tensor)
        return tensor.to(device=device, copy=True, non_blocking=device.type == "cuda")

    slots: dict[tuple[int, int], _GDPCache | _KVCache] = {}
    for key, slot in cache.slots.items():
        if isinstance(slot, _GDPCache):
            gdp = _GDPCache(copy_tensor(slot.state))
            gdp.conv_tail = copy_tensor(slot.conv_tail)
            slots[key] = gdp
        else:
            kv = _KVCache()
            kv.k, kv.v = copy_tensor(slot.k), copy_tensor(slot.v)
            slots[key] = kv
    return DoryCache(cache.loops, slots)


def _precompute_teacher_topk(
    model: DoryTorchModel,
    examples: list[Example],
    *,
    passes: int,
    top_k: int,
    chunk_size: int = _TEACHER_CHUNK_SIZE,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Precompute frozen teacher top-k raw logits for every target token in CPU RAM.

    Prefill each common guide once. Keep only one working cache on CUDA and
    reduce target logits in chunks to bound peak memory for long guides.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    device = model.device
    vocab_size = model.cfg.vocab_size
    k_eff = min(int(top_k), vocab_size)
    cached_targets: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def prefill(prompt: list[int], cache: DoryCache) -> torch.Tensor:
        logits = None
        for i in range(0, len(prompt), chunk_size):
            ids = torch.tensor([prompt[i : i + chunk_size]], dtype=torch.long, device=device)
            logits = model(ids, passes=passes, cache=cache, logits_start=-1)
        assert logits is not None
        return logits[0]

    with torch.inference_mode():
        model.set_loops(passes)
        for group in _teacher_prefix_groups(examples, chunk_size):
            common_len = _teacher_prefix_length([examples[idx] for idx in group])
            # Preserve the exact kernel shapes of independent prefills. Splitting
            # a partial chunk at a header boundary can change even the top-k IDs.
            common_len -= common_len % chunk_size
            base = None
            if common_len:
                base = model.make_cache()
                prefill(examples[group[0]][0][:common_len], base)
                if device.type == "cuda":
                    # Two 40k-token attention caches would compete with the frozen weights.
                    base = _clone_teacher_cache(base, torch.device("cpu"), pin_memory=True)

            for idx in group:
                t_prompt, t_target = examples[idx]
                cache = model.make_cache() if base is None else _clone_teacher_cache(base, device)
                last_prompt_logit = prefill(t_prompt[common_len:], cache)
                parts = [torch.topk(last_prompt_logit.float(), k=k_eff, dim=-1)]
                tgt_in = t_target[:-1]
                for i in range(0, len(tgt_in), chunk_size):
                    ids = torch.tensor([tgt_in[i : i + chunk_size]], dtype=torch.long, device=device)
                    logits = model(ids, passes=passes, cache=cache)[0]
                    parts.append(torch.topk(logits.float(), k=k_eff, dim=-1))
                    del logits
                vals, indices = zip(*parts)
                cached_targets[idx] = (torch.cat(indices).int().cpu(), torch.cat(vals).bfloat16().cpu())
                del cache
    return [cached_targets[i] for i in range(len(examples))]


def capture_s0_snapshot(
    model: DoryTorchModel,
    tokenizer: Any,
    *,
    skill_text: str,
    out_path: Path,
    passes: int = 4,
    snapshot_loop: str = "last",
    chunk_size: int = 512,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Zero-gradient `S0_snapshot` baseline: run `SKILL.md` once and save final GDP states."""
    if snapshot_loop not in ("last", "mean", "first"):
        raise ValueError(f"Unsupported snapshot_loop: {snapshot_loop!r}")
    from .catalog import check_records_eval_overlap

    if check_records_eval_overlap([("snapshot", skill_text)]):
        raise ValueError("Snapshot guide overlaps held-out material")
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
            _ = model(ids, passes=passes, cache=cache, logits_start=-1)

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
            "family": "dory2",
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
        "model_dir": str(model_dir) if model_dir is not None else None,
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
    *,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train one Wave 1 Dory 2.0 adapter arm and write `.safetensors` + `.meta.json`."""
    validate_s0_options(cfg.arm, cfg.init_s0_path, cfg.frozen_s0_path, cfg.out_path)
    validate_teacher_manual(cfg.arm, cfg.loss, cfg.teacher_manual_path)
    if cfg.grad_accum < 1:
        raise ValueError("grad_accum must be positive")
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
            model_dir=model_dir,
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
    records, manual_meta = apply_teacher_manual(records, cfg.teacher_manual_path)

    if cfg.loss == "kl" and not all("teacher_messages" in r for r in records):
        raise ValueError(
            "loss='kl' requires Blood distillation records with 'teacher_messages'; "
            "use --loss ce for OpenCode SFT JSONL"
        )

    keys = tuple(f"p{site}" for site in DORY_GDP_SITES)
    shape = (model.cfg.linear_num_value_heads, model.cfg.linear_value_head_dim, model.cfg.linear_key_head_dim)
    frozen_s0 = None
    frozen_meta = {}
    if cfg.frozen_s0_path is not None:
        frozen_s0, digest = load_s0_init_tensors(
            cfg.frozen_s0_path, keys, shape, device, option="--frozen-s0",
        )
        frozen_meta = {"frozen_s0_path": str(cfg.frozen_s0_path), "frozen_s0_sha256": digest}

    # Encode student sequences upfront (supports both Blood distill records and OpenCode SFT `messages`).
    student_examples: list[tuple[list[int], list[int]]] = []
    for rec in records:
        if "target_completion" in rec:
            s_msgs = _student_messages_for_mode(rec["student_messages"], cfg.student_mode)
            target_text = str(rec["target_completion"])
        elif "messages" in rec:
            student_examples.extend(supervised_turns(tokenizer, rec, max_seq_len=cfg.max_seq_len))
            continue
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
        teacher_examples = [
            _encode_example(tokenizer, rec["teacher_messages"], str(rec["target_completion"]),
                            max_seq_len=0, tools=rec.get("tools")) for rec in records
        ]
        teacher_topk, teacher_cache_hit = teacher_targets(
            model=model, tokenizer=tokenizer, cfg=cfg, family="dory2", pack_sha256=distill_sha256,
            teacher=teacher_examples, student=student_examples,
            teacher_manual_sha256=manual_meta.get("teacher_manual_sha256"),
            prefill_chunk_size=_TEACHER_CHUNK_SIZE,
            compute=lambda: _precompute_teacher_topk(model, teacher_examples, passes=cfg.passes, top_k=cfg.top_k),
        )
        teacher_precompute_s = round(time.perf_counter() - t0, 3)

    # Allocate trainable parameters strictly for the requested arm.
    want_s0 = "s0" in cfg.arm.split("+")
    want_o = "o" in cfg.arm.split("+")
    want_d = "d" in cfg.arm.split("+")

    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    s0_params: dict[str, nn.Parameter] | None = None
    o_params: dict[str, nn.Parameter] | None = None
    lora_params: dict[str, tuple[nn.Parameter, nn.Parameter, float]] | None = None
    init_tensors = None
    init_s0_sha256: str | None = None

    if want_s0:
        if cfg.init_s0_path is not None:
            init_tensors, init_s0_sha256 = load_s0_init_tensors(
                cfg.init_s0_path, keys, shape, torch.device("cpu"),
            )
            # Keep the checkpoint independent of optimizer updates, including on CPU.
            s0_params = {k: nn.Parameter(v.to(device=device, copy=True)) for k, v in init_tensors.items()}
        else:
            s0_params = {k: nn.Parameter(torch.zeros(shape, device=device, dtype=torch.float32)) for k in keys}
    student_s0 = s0_params if want_s0 else frozen_s0
    if want_o:
        o_params = {k: nn.Parameter(torch.zeros(shape, device=device, dtype=torch.float32)) for k in keys}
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

    frozen_prefix_layers = model.frozen_prefix_layers(lora_params)
    prelude_cache = _precompute_student_prelude(model, student_examples, frozen_prefix_layers)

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
            full_ids = torch.tensor([s_prompt + s_target], dtype=torch.long, device=device)
            tgt_tensor = torch.tensor(s_target, dtype=torch.long, device=device)
            p_len = len(s_prompt)
            t_len = len(s_target)

            prelude_hidden = None
            if prelude_cache is not None:
                prelude_hidden = prelude_cache[rec_idx].to(device, non_blocking=device.type == "cuda")
            logits = model(
                full_ids,
                passes=cfg.passes,
                s0=student_s0,
                s_offset=o_params,
                lora=lora_params,
                grad_checkpoint=cfg.grad_checkpoint,
                logits_start=p_len - 1,
                prelude_hidden=prelude_hidden,
                prelude_layer_count=frozen_prefix_layers if prelude_hidden is not None else 0,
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
            denom = window_size(idx_in_epoch, len(perm), cfg.grad_accum)
            (loss / denom).backward()
            ep_loss_sum += float(loss.detach().item())
            ep_tokens += t_len
            accum_count += 1

            if accum_count >= cfg.grad_accum or is_last:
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
        "family": "dory2",
        "adapter_kind": adapter_kind,
        "arm": cfg.arm,
        "loss": cfg.loss,
        "passes": str(cfg.passes),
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
                "lora_scope": cfg.lora_scope,
            }
        )
    state_stats = s0_training_stats(s0_params, init_tensors) if s0_params is not None else {}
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
        "supervised_turns": len(student_examples),
        "num_records": len(records),
        **training_metadata(cfg, model_dir),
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
        "frozen_prefix_layers": frozen_prefix_layers,
        "prelude_cache_bytes": sum(h.nbytes for h in prelude_cache) if prelude_cache is not None else 0,
        "teacher_cache_hit": teacher_cache_hit,
        **manual_meta,
        "teacher_cache_path": str(cfg.teacher_cache_path) if cfg.teacher_cache_path is not None else None,
        "init_s0_path": str(cfg.init_s0_path) if (want_s0 and cfg.init_s0_path is not None) else None,
        "init_s0_sha256": init_s0_sha256,
        **frozen_meta,
        **state_stats,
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
    validate_s0_options(cfg.arm, cfg.init_s0_path, cfg.frozen_s0_path, cfg.out_path)
    validate_teacher_manual(cfg.arm, cfg.loss, cfg.teacher_manual_path)
    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(resolved)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    folder = Path(model_dir)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(repo_id=str(model_dir)))
    tokenizer = DoryTokenizer(folder)
    model = DoryTorchModel.from_folder(folder, device=dev, dtype=dtype)
    return train_dory_adapter(model, tokenizer, cfg, model_dir=model_dir)
