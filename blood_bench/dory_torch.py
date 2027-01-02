"""Self-contained MIT PyTorch implementation of NVIDIA Nemotron-Labs Dory 2.0 4B.

Architecture and tensor layout follow NVIDIA's Dory 2.0 specification and
NetProjects' MIT MLX reference (`dory2.py`, Copyright (c) 2026 NetProjects).
Loads both NetProjects MLX BF16 checkpoints (`block_types`, `conv1d.weight`
shaped `[C, K, 1]`) and native PyTorch/Hugging Face BF16 checkpoints
(`layer_types`, `conv1d.weight` shaped `[C, 1, K]`) directly via `safetensors`
without requiring `transformers` to register a `dory2` model class.

Supports:
- Loop depth control `k in {1, 2, 3, 4}` (`set_loops(k)`).
- Incremental KV + Gated DeltaProduct (GDP) recurrent caching for fast serving.
- Native `S0` (initial recurrent state) and `O` (`s_offset`, non-decaying
  readout offset) hooks on the 11 middle-block GDP sites.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F

# 1-indexed physical sites for the 11 recurrent-block GDP layers in Dory 2.0 4B.
DORY_GDP_SITES: tuple[int, ...] = (15, 17, 19, 22, 24, 26, 29, 31, 33, 36, 38)
_DEFAULT_LAYOUT = "DFDFDAFDFDFDAFDFDFDAFDFDFDAFDFDFDAFDFDFDFDAFDFDFDFDF"
_KIND_MAP = {"D": "linear_attention", "F": "mlp", "A": "full_attention"}

_FLA_CHUNK_GDR_UNSET = object()
_FLA_CHUNK_GDR: Any = _FLA_CHUNK_GDR_UNSET


def _get_fla_chunk_gdr() -> Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None:
    """Lazily import MIT `flash-linear-attention` chunk_gated_delta_rule if installed."""
    global _FLA_CHUNK_GDR
    if _FLA_CHUNK_GDR is _FLA_CHUNK_GDR_UNSET:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            _FLA_CHUNK_GDR = chunk_gated_delta_rule
        except Exception:
            _FLA_CHUNK_GDR = None
    return _FLA_CHUNK_GDR


def fla_chunk_gdr_available() -> bool:
    """Return True when the optional `fla` fused Triton kernel is importable and enabled."""
    return os.environ.get("BLOOD_BENCH_DISABLE_FLA") != "1" and _get_fla_chunk_gdr() is not None


@dataclass
class DoryConfig:
    vocab_size: int = 131072
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_hidden_layers: int = 52
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    n_recurrent_loops: int = 4
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    tie_word_embeddings: bool = False
    hidden_act: str = "relu2"
    layer_types: tuple[str, ...] = tuple(_KIND_MAP[c] for c in _DEFAULT_LAYOUT)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DoryConfig":
        layer_types = raw.get("layer_types") or raw.get("block_types")
        if layer_types is None:
            raise ValueError("Dory 2.0 config.json must define `layer_types` or `block_types`.")
        cfg = cls(
            vocab_size=int(raw.get("vocab_size", 131072)),
            hidden_size=int(raw.get("hidden_size", 3072)),
            intermediate_size=int(raw.get("intermediate_size", 12288)),
            num_hidden_layers=int(raw.get("num_hidden_layers", len(layer_types))),
            num_attention_heads=int(raw.get("num_attention_heads", 24)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim", 128)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            linear_num_value_heads=int(raw.get("linear_num_value_heads", 96)),
            linear_value_head_dim=int(raw.get("linear_value_head_dim", 32)),
            linear_num_key_heads=int(raw.get("linear_num_key_heads", 8)),
            linear_key_head_dim=int(raw.get("linear_key_head_dim", 64)),
            linear_conv_kernel_dim=int(raw.get("linear_conv_kernel_dim", 4)),
            linear_num_householder=int(raw.get("linear_num_householder", 3)),
            n_input_layers=int(raw.get("n_input_layers", 14)),
            n_recurrent_layers=int(raw.get("n_recurrent_layers", 24)),
            n_output_layers=int(raw.get("n_output_layers", 14)),
            n_recurrent_loops=int(raw.get("n_recurrent_loops", 4)),
            loop_conditioning_hidden_size=int(raw.get("loop_conditioning_hidden_size", 256)),
            loop_conditioning_max_loops=int(raw.get("loop_conditioning_max_loops", 4)),
            loop_adapter_rank=int(raw.get("loop_adapter_rank", 256)),
            loop_input_mixing=bool(raw.get("loop_input_mixing", True)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            hidden_act=str(raw.get("hidden_act", "relu2")),
            layer_types=tuple(str(x) for x in layer_types),
        )
        if cfg.hidden_act != "relu2":
            raise ValueError(f"Unsupported Dory hidden_act: {cfg.hidden_act!r}")
        if cfg.n_input_layers + cfg.n_recurrent_layers + cfg.n_output_layers != cfg.num_hidden_layers:
            raise ValueError("Dory layer counts do not sum to num_hidden_layers.")
        if len(cfg.layer_types) != cfg.num_hidden_layers:
            raise ValueError("len(layer_types) does not match num_hidden_layers.")
        return cfg


def _rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


class _RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (_rms(x.float(), self.eps) * self.weight.float()).to(x.dtype)


class _GDPCache:
    """Per-(site, loop) conv1d tail + FP32 recurrent state `[B, hv, dv, dk]`."""

    def __init__(self, state: torch.Tensor | None = None) -> None:
        self.conv_tail: torch.Tensor | None = None
        self.state: torch.Tensor | None = state


class _KVCache:
    """Per-(site, loop) incremental attention key/value cache."""

    def __init__(self) -> None:
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None:
            self.k = k
            self.v = v
        else:
            assert self.v is not None
            self.k = torch.cat((self.k, k), dim=2)
            self.v = torch.cat((self.v, v), dim=2)
        return self.k, self.v


class DoryCache:
    """Serving cache keyed by `(site_1based, loop_0based)`."""

    def __init__(self, loops: int, slots: dict[tuple[int, int], _GDPCache | _KVCache]) -> None:
        self.loops = loops
        self.slots = slots


def _apply_linear(
    linear: nn.Linear,
    x: torch.Tensor,
    lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None,
    key: str,
) -> torch.Tensor:
    out = linear(x)
    if lora is not None and key in lora:
        lora_a, lora_b, scale = lora[key]
        delta = F.linear(F.linear(x, lora_a.to(x.dtype)), lora_b.to(x.dtype))
        out = out + delta * scale
    return out


def iter_lora_targets(
    cfg: DoryConfig,
    *,
    placement: str = "disjoint",
    scope: str = "all",
) -> list[tuple[str, int, int]]:
    """Return `(projection_key, in_features, out_features)` for Dory LoRA (`D`).

    - `placement="disjoint"`: MLP (`up_proj`, `down_proj`) + full-attention
      (`q_proj`, `k_proj`, `v_proj`, `o_proj`) projections ONLY — zero overlap
      with the recurrent GDP layers where `S0` and `O` (`s_offset`) sit.
    - `placement="all"`: additionally includes GDP (`v_proj`, `k_proj`, `q_proj`,
      `z_proj`, `out_proj`) for overlapping interference ablations.
    - `scope="all"` targets all 52 layers; `scope="recurrent"` targets only the
      24 middle recurrent-block layers (`n_input_layers .. n_input+n_recurrent-1`);
      `scope="recurrent_bridge"` adds the immediate prelude exit (`12:A, 13:F`)
      and coda entry (`38:F`) boundary layers around the looped block.
    """
    if placement not in ("disjoint", "all"):
        raise ValueError(f"Unsupported LoRA placement: {placement!r}")
    if scope not in ("all", "recurrent", "recurrent_bridge"):
        raise ValueError(f"Unsupported LoRA scope: {scope!r}")

    if scope == "recurrent":
        lo = cfg.n_input_layers
        hi = cfg.n_input_layers + cfg.n_recurrent_layers
    elif scope == "recurrent_bridge":
        lo = max(0, cfg.n_input_layers - 2)
        hi = min(cfg.num_hidden_layers, cfg.n_input_layers + cfg.n_recurrent_layers + 1)
    else:
        lo = 0
        hi = cfg.num_hidden_layers
    w = cfg.hidden_size
    kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    m = cfg.linear_num_householder

    targets: list[tuple[str, int, int]] = []
    for idx in range(lo, hi):
        ltype = cfg.layer_types[idx]
        prefix = f"layers.{idx}.mixer"
        if ltype == "mlp":
            targets.append((f"{prefix}.up_proj", w, cfg.intermediate_size))
            targets.append((f"{prefix}.down_proj", cfg.intermediate_size, w))
        elif ltype == "full_attention":
            targets.append((f"{prefix}.q_proj", w, cfg.head_dim * cfg.num_attention_heads))
            targets.append((f"{prefix}.k_proj", w, cfg.head_dim * cfg.num_key_value_heads))
            targets.append((f"{prefix}.v_proj", w, cfg.head_dim * cfg.num_key_value_heads))
            targets.append((f"{prefix}.o_proj", cfg.head_dim * cfg.num_attention_heads, w))
        elif ltype == "linear_attention" and placement == "all":
            targets.append((f"{prefix}.v_proj", w, m * vd))
            targets.append((f"{prefix}.k_proj", w, m * kd))
            targets.append((f"{prefix}.q_proj", w, kd))
            targets.append((f"{prefix}.z_proj", w, vd))
            targets.append((f"{prefix}.out_proj", vd, w))
    return targets


class _GDP(nn.Module):
    """Gated DeltaProduct mixer with `m` Householder updates per token (FP32 state)."""

    def __init__(self, cfg: DoryConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.prefix = f"layers.{layer_idx}.mixer"
        self.m = cfg.linear_num_householder
        self.hk = cfg.linear_num_key_heads
        self.hv = cfg.linear_num_value_heads
        self.dk = cfg.linear_key_head_dim
        self.dv = cfg.linear_value_head_dim
        self.eps = cfg.rms_norm_eps
        self.kernel_size = cfg.linear_conv_kernel_dim
        kd = self.hk * self.dk
        vd = self.hv * self.dv
        w = cfg.hidden_size
        self.v_proj = nn.Linear(w, self.m * vd, bias=False)
        self.k_proj = nn.Linear(w, self.m * kd, bias=False)
        self.q_proj = nn.Linear(w, kd, bias=False)
        self.a_proj = nn.Linear(w, self.hv, bias=False)
        self.b_proj = nn.Linear(w, self.m * self.hv, bias=False)
        self.z_proj = nn.Linear(w, vd, bias=False)
        self.out_proj = nn.Linear(vd, w, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.hv))
        self.dt_bias = nn.Parameter(torch.ones(self.hv))
        channels = self.m * vd + (self.m + 1) * kd
        self.conv1d = nn.Conv1d(channels, channels, self.kernel_size, groups=channels, bias=False)
        self.norm = _RMSNorm(vd, eps=self.eps)

    def forward(
        self,
        x: torch.Tensor,
        cache: _GDPCache | None = None,
        s0: torch.Tensor | None = None,
        s_offset: torch.Tensor | None = None,
        lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
    ) -> torch.Tensor:
        batch, length, _ = x.shape
        m, hk, hv, dk, dv = self.m, self.hk, self.hv, self.dk, self.dv
        p = self.prefix
        mixed = torch.cat(
            (
                _apply_linear(self.v_proj, x, lora, f"{p}.v_proj"),
                _apply_linear(self.k_proj, x, lora, f"{p}.k_proj"),
                _apply_linear(self.q_proj, x, lora, f"{p}.q_proj"),
            ),
            dim=-1,
        )
        keep = self.kernel_size - 1
        if cache is not None and cache.conv_tail is not None:
            conv_in = torch.cat((cache.conv_tail, mixed), dim=1)
        else:
            pad = mixed.new_zeros((batch, keep, mixed.shape[-1]))
            conv_in = torch.cat((pad, mixed), dim=1)
        if cache is not None:
            # At batch size one the slice is already contiguous and retains the full prefill.
            cache.conv_tail = conv_in[:, -keep:, :].clone()

        conv = F.silu(self.conv1d(conv_in.transpose(1, 2)).transpose(1, 2))
        v, k, q = conv.split((m * hv * dv, m * hk * dk, hk * dk), dim=-1)
        v = v.reshape(batch, length, m, hv, dv)
        k = k.reshape(batch, length, m, hk, dk)
        q = q.reshape(batch, length, hk, dk)

        # Match MLX normalize_qk rounding: unit-norm k, query scaled by dk^-0.5.
        k = _rms(k.float(), 1e-6 / dk).to(x.dtype) * (dk**-0.5)
        q = _rms(q.float(), 1e-6 / dk).to(x.dtype) / dk
        q_exp = q.repeat_interleave(hv // hk, dim=-2)
        k_exp = k.repeat_interleave(hv // hk, dim=-2)

        interval = F.softplus(self.a_proj(x).float() + self.dt_bias.float())
        log_decay = -self.A_log.float().exp() * interval
        beta = self.b_proj(x).sigmoid().reshape(batch, length, m, hv, 1).float()

        if cache is not None and cache.state is not None:
            state = cache.state
            if state.shape[0] != batch:
                state = state.expand(batch, -1, -1, -1).contiguous()
        elif s0 is not None:
            t = s0.to(device=x.device, dtype=torch.float32)
            state = t.unsqueeze(0).expand(batch, -1, -1, -1) if t.ndim == 3 else t
        else:
            state = x.new_zeros((batch, hv, dv, dk), dtype=torch.float32)

        fla_fn = (
            _get_fla_chunk_gdr()
            if (
                length > 1
                and x.is_cuda
                and dk >= 16
                and dv >= 16
                and os.environ.get("BLOOD_BENCH_DISABLE_FLA") != "1"
            )
            else None
        )

        if fla_fn is None:
            v, k_exp, q_exp = v.float(), k_exp.float(), q_exp.float()

        # Sum gradients from the kernel and offset readout in FP32 before
        # rounding back to the projection dtype, as in the unfused recurrence.
        q_readout = q_exp.float() if s_offset is not None and q_exp.requires_grad else q_exp

        if length == 1:
            decay = torch.exp(log_decay)
            state = state * decay[:, 0, :, None, None]
            for step in range(m):
                key = k_exp[:, 0, step, :, None, :]
                residual = v[:, 0, step] - (state * key).sum(-1)
                state = state + (residual * beta[:, 0, step]).unsqueeze(-1) * key
            out_f = (state * q_exp[:, 0, :, None, :]).sum(-1).unsqueeze(1)
        elif fla_fn is not None:
            # Map m-step Householder GDP onto fla's chunked gated delta rule over length*m virtual steps:
            # decay is applied only on step 0 of each token (log_decay <= 0, 0 on steps 1..m-1),
            # and query readout is taken after the final Householder step (index m - 1).
            q_virt = x.new_zeros((batch, length, m, hv, dk))
            q_virt[:, :, m - 1] = q_readout
            q_fla = q_virt.reshape(batch, length * m, hv, dk).contiguous()
            k_fla = k_exp.reshape(batch, length * m, hv, dk).contiguous()
            v_fla = v.to(x.dtype).reshape(batch, length * m, hv, dv).contiguous()
            g_virt = torch.zeros((batch, length, m, hv), device=x.device, dtype=torch.float32)
            g_virt[:, :, 0] = log_decay
            g_fla = g_virt.reshape(batch, length * m, hv).contiguous()
            beta_fla = beta.squeeze(-1).reshape(batch, length * m, hv).contiguous()
            init_state = state.transpose(-1, -2).contiguous()
            out_virt, final_state = fla_fn(
                q_fla,
                k_fla,
                v_fla,
                g_fla,
                beta_fla,
                scale=1.0,
                initial_state=init_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=False,
            )
            out_f = out_virt[:, m - 1 :: m].float()
            if final_state is not None:
                state = final_state.transpose(-1, -2).float().contiguous()
        else:
            decay = torch.exp(log_decay)
            outputs = []
            for t in range(length):
                state = state * decay[:, t, :, None, None]
                for step in range(m):
                    key = k_exp[:, t, step, :, None, :]
                    residual = v[:, t, step] - (state * key).sum(-1)
                    state = state + (residual * beta[:, t, step]).unsqueeze(-1) * key
                outputs.append((state * q_exp[:, t, :, None, :]).sum(-1))
            out_f = torch.stack(outputs, dim=1)

        if cache is not None:
            cache.state = state

        if s_offset is not None:
            # Non-decaying readout offset: [hv, dv, dk] contracted with expanded query [B, T, hv, dk].
            out_f = out_f + torch.einsum("bthk,hdk->bthd", q_readout.float(), s_offset.float())

        out = out_f.flatten(2).to(x.dtype)
        z_out = _apply_linear(self.z_proj, x, lora, f"{p}.z_proj")
        gated = out.float() * F.silu(z_out.float())
        grouped = _rms(gated.reshape(batch, length, hk, -1), self.eps)
        normed = (grouped.flatten(2) * self.norm.weight.float()).to(x.dtype)
        return _apply_linear(self.out_proj, normed, lora, f"{p}.out_proj")


class _Attention(nn.Module):
    """Grouped-query NoPE attention with optional incremental KV cache."""

    def __init__(self, cfg: DoryConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.prefix = f"layers.{layer_idx}.mixer"
        w, d = cfg.hidden_size, cfg.head_dim
        self.d = d
        self.nh = cfg.num_attention_heads
        self.nkv = cfg.num_key_value_heads
        self.groups = self.nh // self.nkv
        self.q_proj = nn.Linear(w, d * self.nh, bias=False)
        self.k_proj = nn.Linear(w, d * self.nkv, bias=False)
        self.v_proj = nn.Linear(w, d * self.nkv, bias=False)
        self.o_proj = nn.Linear(d * self.nh, w, bias=False)

    def _sdpa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        # A cached prefill mask can force CUDA GQA onto the full attention-matrix
        # path. Expand only the working K/V tensors for masked calls or older builds.
        if self.groups > 1 and kwargs.get("attn_mask") is None:
            try:
                return F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kwargs)
            except TypeError as exc:
                # Older builds lack the keyword. Propagate unrelated errors.
                if "enable_gqa" not in str(exc):
                    raise
            except RuntimeError as exc:
                message = str(exc).lower()
                unsupported = "gqa" in message and ("support" in message or "implemented" in message)
                if not unsupported and "no available kernel" not in message and "no viable backend" not in message:
                    raise
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)
        return F.scaled_dot_product_attention(q, k, v, **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        cache: _KVCache | None = None,
        lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
    ) -> torch.Tensor:
        batch, length, _ = x.shape
        p = self.prefix
        q = _apply_linear(self.q_proj, x, lora, f"{p}.q_proj").reshape(batch, length, self.nh, self.d).transpose(1, 2)
        k = _apply_linear(self.k_proj, x, lora, f"{p}.k_proj").reshape(batch, length, self.nkv, self.d).transpose(1, 2)
        v = _apply_linear(self.v_proj, x, lora, f"{p}.v_proj").reshape(batch, length, self.nkv, self.d).transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v)
        total_len = k.shape[2]
        if length == 1:
            y = self._sdpa(q, k, v, is_causal=False)
        elif total_len == length:
            y = self._sdpa(q, k, v, is_causal=True)
        else:
            # Chunked prefill with existing prefix: causal mask offset by past length.
            past = total_len - length
            q_pos = torch.arange(past, total_len, device=x.device)[:, None]
            k_pos = torch.arange(total_len, device=x.device)[None, :]
            mask = k_pos <= q_pos
            y = self._sdpa(q, k, v, attn_mask=mask)
        return _apply_linear(self.o_proj, y.transpose(1, 2).reshape(batch, length, -1), lora, f"{p}.o_proj")


class _FFN(nn.Module):
    def __init__(self, cfg: DoryConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.prefix = f"layers.{layer_idx}.mixer"
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
    ) -> torch.Tensor:
        p = self.prefix
        up = _apply_linear(self.up_proj, x, lora, f"{p}.up_proj")
        return _apply_linear(self.down_proj, F.relu(up).square(), lora, f"{p}.down_proj")


class _LoopConditioning(nn.Module):
    def __init__(self, cfg: DoryConfig) -> None:
        super().__init__()
        c = cfg.loop_conditioning_hidden_size
        w, r = cfg.hidden_size, cfg.loop_adapter_rank
        self.rank = r
        self.gamma_head = nn.Linear(c, w)
        self.beta_head = nn.Linear(c, w)
        self.gate_head = nn.Linear(c, w)
        if r:
            self.down_proj = nn.Linear(w, r, bias=False)
            self.up_proj = nn.Linear(r, w, bias=False)
            self.adapter_gate = nn.Linear(c, r)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = x * (1.0 + self.gamma_head(cond)) + self.beta_head(cond)
        if self.rank:
            y = y + self.up_proj(self.down_proj(y) * self.adapter_gate(cond))
        return y, 1.0 + self.gate_head(cond)


class _DecoderLayer(nn.Module):
    def __init__(self, cfg: DoryConfig, idx: int) -> None:
        super().__init__()
        self.site = idx + 1
        self.layer_type = cfg.layer_types[idx]
        self.norm = _RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer: nn.Module = _GDP(cfg, layer_idx=idx)
        elif self.layer_type == "full_attention":
            self.mixer = _Attention(cfg, layer_idx=idx)
        elif self.layer_type == "mlp":
            self.mixer = _FFN(cfg, layer_idx=idx)
        else:
            raise ValueError(f"Unknown Dory layer type: {self.layer_type!r}")
        if idx >= cfg.n_input_layers:
            self.loop_conditioning = _LoopConditioning(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
        cache: _GDPCache | _KVCache | None = None,
        s0: torch.Tensor | None = None,
        s_offset: torch.Tensor | None = None,
        lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
    ) -> torch.Tensor:
        z = self.norm(x)
        gate: torch.Tensor | None = None
        if cond is not None:
            z, gate = self.loop_conditioning(z, cond)
        if self.layer_type == "mlp":
            branch = self.mixer(z, lora=lora)
        elif self.layer_type == "full_attention":
            branch = self.mixer(z, cache=cache, lora=lora)
        else:
            branch = self.mixer(z, cache=cache, s0=s0, s_offset=s_offset, lora=lora)
        return x + (branch * gate if gate is not None else branch)


class _LoopConditioner(nn.Module):
    def __init__(self, cfg: DoryConfig) -> None:
        super().__init__()
        c = cfg.loop_conditioning_hidden_size
        self.max_loops = cfg.loop_conditioning_max_loops
        self.mlp = nn.Sequential(nn.Linear(c * 2, c), nn.SiLU(), nn.Linear(c, c))

    def forward(self, cycle: int, passes: int) -> torch.Tensor:
        ref = self.mlp[0].bias
        half = ref.numel() // 2
        i = torch.arange(half, dtype=torch.float32, device=ref.device)
        freq = torch.exp((-math.log(100.0) * i) / half)
        progress = (cycle / passes) * freq * 100.0
        budget = (min(passes, self.max_loops) / self.max_loops) * freq * 100.0
        inputs = torch.cat((progress.cos(), progress.sin(), budget.cos(), budget.sin()))
        return self.mlp(inputs.to(ref.dtype))


class _LoopSeam(nn.Module):
    def __init__(self, cfg: DoryConfig) -> None:
        super().__init__()
        c, w = cfg.loop_conditioning_hidden_size, cfg.hidden_size
        self.mixing = cfg.loop_input_mixing
        self.entry_norm = _RMSNorm(w, eps=cfg.rms_norm_eps)
        self.entry_gamma = nn.Linear(c, w)
        self.entry_beta = nn.Linear(c, w)
        self.exit_gate = nn.Linear(c, w)
        if self.mixing:
            self.input_mix = nn.Linear(c, w)

    def forward(self, source: torch.Tensor, anchor: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.entry_norm(source) * (1.0 + self.entry_gamma(cond)) + self.entry_beta(cond)
        if self.mixing:
            x = x + self.input_mix(cond) * anchor
        return x


class _StateUpdate(nn.Module):
    def __init__(self, cfg: DoryConfig) -> None:
        super().__init__()
        w = cfg.hidden_size
        self.proj = nn.Linear(w, w)
        self.base_alpha_raw = nn.Parameter(torch.zeros(w))

    def forward(self, state: torch.Tensor, branch: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        rate = self.proj(source).sigmoid() * F.softplus(self.base_alpha_raw)
        return state + rate * (branch - state)


class DoryTorchModel(nn.Module):
    """Pure-PyTorch Dory 2.0 4B model with incremental caching and `S0` / `O` / `D` hooks."""

    def __init__(self, cfg: DoryConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(_DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.loop_conditioner = _LoopConditioner(cfg)
        self.loop_seam = _LoopSeam(cfg)
        self.state_update = _StateUpdate(cfg)
        self.norm_f = _RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = (
            None if cfg.tie_word_embeddings else nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        )
        self.n_loops = cfg.n_recurrent_loops

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    def set_loops(self, k: int) -> None:
        if not 1 <= k <= self.cfg.loop_conditioning_max_loops:
            raise ValueError(f"loops must be 1..{self.cfg.loop_conditioning_max_loops}, got {k}")
        self.n_loops = int(k)

    def frozen_prefix_layers(
        self, lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
    ) -> int:
        """S0 and O enter in the recurrent block. LoRA can enter earlier."""
        stop = self.cfg.n_input_layers
        for key in lora or ():
            # Use actual targets: disjoint placement skips GDP layers.
            stop = min(stop, int(key.split(".", 2)[1]))
        if not torch.is_grad_enabled():
            return stop
        # Preserve gradients for callers training any of the base weights.
        if self.embed_tokens.weight.requires_grad:
            return 0
        for idx in range(stop):
            if any(p.requires_grad for p in self.layers[idx].parameters()):
                return idx
        return stop

    @torch.no_grad()
    def encode_prelude(self, input_ids: torch.Tensor, num_layers: int) -> torch.Tensor:
        """Encode the embedding and the first num_layers unadapted prelude layers."""
        if not 0 <= num_layers <= self.cfg.n_input_layers:
            raise ValueError("num_layers must be within the prelude")
        h = self.embed_tokens(input_ids)
        for idx in range(num_layers):
            h = self.layers[idx](h)
        return h

    def make_cache(self, s0: dict[str, torch.Tensor] | None = None) -> DoryCache:
        """Allocate per-(site, loop) caches, optionally seeded with `S0` states."""
        lo = self.cfg.n_input_layers
        hi = lo + self.cfg.n_recurrent_layers
        slots: dict[tuple[int, int], _GDPCache | _KVCache] = {}
        for idx, ltype in enumerate(self.cfg.layer_types):
            if ltype == "mlp":
                continue
            site = idx + 1
            loops = range(self.n_loops) if lo <= idx < hi else (0,)
            for loop_idx in loops:
                if ltype == "full_attention":
                    slots[(site, loop_idx)] = _KVCache()
                else:
                    init_state = None
                    if s0 is not None and f"p{site}" in s0:
                        t = s0[f"p{site}"].to(device=self.device, dtype=torch.float32)
                        init_state = t.unsqueeze(0).clone() if t.ndim == 3 else t.clone()
                    slots[(site, loop_idx)] = _GDPCache(state=init_state)
        return DoryCache(loops=self.n_loops, slots=slots)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        passes: int | None = None,
        cache: DoryCache | None = None,
        s0: dict[str, torch.Tensor] | None = None,
        s_offset: dict[str, torch.Tensor] | None = None,
        lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
        grad_checkpoint: bool = False,
        logits_start: int | None = None,
        prelude_hidden: torch.Tensor | None = None,
        prelude_layer_count: int = 0,
    ) -> torch.Tensor:
        k = self.n_loops if passes is None else int(passes)
        if cache is not None and cache.loops != k:
            raise ValueError(f"Cache was created for loops={cache.loops}, got passes={k}")

        lo = self.cfg.n_input_layers
        hi = lo + self.cfg.n_recurrent_layers
        use_ckpt = grad_checkpoint and cache is None and torch.is_grad_enabled()
        if not 0 <= prelude_layer_count <= lo:
            raise ValueError("prelude_layer_count must be within the prelude")
        if prelude_hidden is None and prelude_layer_count:
            raise ValueError("Skipping prelude layers requires prelude_hidden")
        # Incremental calls must update every layer's KV or GDP cache.
        frozen = 0
        if prelude_hidden is not None or (cache is None and torch.is_grad_enabled()):
            frozen = self.frozen_prefix_layers(lora)

        def run_layer(idx: int, x: torch.Tensor, cond: torch.Tensor | None, loop_idx: int) -> torch.Tensor:
            layer = self.layers[idx]
            site = idx + 1
            slot = cache.slots.get((site, loop_idx)) if cache is not None else None
            in_rec = lo <= idx < hi
            init_s0 = s0.get(f"p{site}") if (s0 is not None and in_rec and cache is None) else None
            off = s_offset.get(f"p{site}") if (s_offset is not None and in_rec) else None
            if use_ckpt:
                return torch.utils.checkpoint.checkpoint(
                    lambda _x, _c, _s0, _off: layer(_x, cond=_c, cache=None, s0=_s0, s_offset=_off, lora=lora),
                    x,
                    cond,
                    init_s0,
                    off,
                    use_reentrant=False,
                    preserve_rng_state=False,  # Dory layers have no dropout.
                )
            return layer(x, cond=cond, cache=slot, s0=init_s0, s_offset=off, lora=lora)

        if prelude_hidden is None:
            h = self.embed_tokens(input_ids)
        else:
            if cache is not None:
                raise ValueError("prelude_hidden cannot be used with an incremental cache")
            if prelude_layer_count > frozen:
                raise ValueError("prelude_hidden would skip a trainable layer")
            if prelude_hidden.shape != (*input_ids.shape, self.cfg.hidden_size):
                raise ValueError("prelude_hidden shape does not match input_ids and hidden_size")
            if prelude_hidden.device != self.device or prelude_hidden.dtype != self.embed_tokens.weight.dtype:
                raise ValueError("prelude_hidden must match the model device and dtype")
            h = prelude_hidden
            # An inference tensor cannot be saved for backward by a trainable layer.
            if torch.is_grad_enabled() and h.is_inference():
                h = h.clone()
        for idx in range(prelude_layer_count, lo):
            if idx < frozen and not h.requires_grad:
                with torch.no_grad():
                    h = self.layers[idx](h)
            else:
                h = run_layer(idx, h, None, 0)

        anchor = h
        state = h
        cond: torch.Tensor | None = None
        for loop_idx in range(k):
            cycle = loop_idx + 1
            cond = self.loop_conditioner(cycle, k)
            source = state + anchor
            entry = source if loop_idx == 0 else self.loop_seam(source, anchor, cond)
            branch = entry
            for idx in range(lo, hi):
                branch = run_layer(idx, branch, cond, loop_idx)
            proposed = self.state_update(state, branch, source)
            gate = self.loop_seam.exit_gate(cond) + (1.0 if loop_idx == 0 else 0.0)
            state = state + gate * (proposed - state)

        h = state
        for idx in range(hi, self.cfg.num_hidden_layers):
            h = run_layer(idx, h, cond, 0)
        if logits_start is not None:
            h = h[:, logits_start:, :]
        h = self.norm_f(h)
        if self.lm_head is None:
            return F.linear(h, self.embed_tokens.weight)
        return self.lm_head(h)

    @classmethod
    def tiny(cls, seed: int = 0) -> "DoryTorchModel":
        """Deterministic tiny CPU fixture with all 52 physical sites for unit tests."""
        cfg = DoryConfig(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            loop_conditioning_hidden_size=8,
            loop_adapter_rank=4,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls(cfg).float().eval()
        return model

    @classmethod
    def from_folder(
        cls,
        folder: Path | str,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "DoryTorchModel":
        """Load a Dory 2.0 4B safetensors checkpoint folder onto `device`."""
        from safetensors import safe_open

        path = Path(folder)
        cfg_file = path / "config.json"
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Missing config.json in {path}")
        cfg = DoryConfig.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))

        index_file = path / "model.safetensors.index.json"
        single_file = path / "model.safetensors"
        if index_file.is_file():
            weight_map = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
            shard_files = [path / name for name in sorted(set(weight_map.values()))]
        elif single_file.is_file():
            shard_files = [single_file]
        else:
            shard_files = sorted(path.glob("model-*.safetensors"))
        if not shard_files:
            raise FileNotFoundError(f"No .safetensors weight files found in {path}")

        with torch.device("meta"):
            model = cls(cfg)

        weights: dict[str, torch.Tensor] = {}
        for shard_path in shard_files:
            with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
                for key in shard.keys():
                    name = key.removeprefix("model.")
                    tensor = shard.get_tensor(key)
                    # NetProjects MLX checkpoints store conv1d.weight as [C, K, 1]; PyTorch expects [C, 1, K].
                    if name.endswith("conv1d.weight") and tensor.ndim == 3 and tensor.shape[2] == 1 and tensor.shape[1] != 1:
                        tensor = tensor.transpose(1, 2).contiguous()
                    if cfg.tie_word_embeddings and name == "lm_head.weight":
                        continue
                    weights[name] = tensor.to(device=device, dtype=dtype)

        model.load_state_dict(weights, strict=True, assign=True)
        model.requires_grad_(False)
        return model.eval()


class DoryTokenizer:
    """Lightweight tokenizer wrapper that avoids `transformers` rejecting `dory2` config."""

    def __init__(self, folder: Path | str) -> None:
        path = Path(folder)
        tok_json = path / "tokenizer.json"
        self.eos_ids: set[int] = set()
        if tok_json.is_file():
            from tokenizers import Tokenizer

            self._tok = Tokenizer.from_file(str(tok_json))
            self._is_hf_fast = True
            for tok_str in ("<|im_end|>", "<|endoftext|>", "</s>"):
                tid = self._tok.token_to_id(tok_str)
                if tid is not None:
                    self.eos_ids.add(int(tid))
            tok_cfg = path / "tokenizer_config.json"
            if tok_cfg.is_file():
                meta = json.loads(tok_cfg.read_text(encoding="utf-8"))
                eos = meta.get("eos_token")
                if isinstance(eos, str):
                    tid = self._tok.token_to_id(eos)
                    if tid is not None:
                        self.eos_ids.add(int(tid))
            gen_cfg = path / "generation_config.json"
            if gen_cfg.is_file():
                gmeta = json.loads(gen_cfg.read_text(encoding="utf-8"))
                eos_id = gmeta.get("eos_token_id")
                if isinstance(eos_id, int):
                    self.eos_ids.add(eos_id)
                elif isinstance(eos_id, list):
                    self.eos_ids.update(int(x) for x in eos_id)
        else:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
            self._is_hf_fast = False
            if getattr(self._tok, "eos_token_id", None) is not None:
                self.eos_ids.add(int(self._tok.eos_token_id))

    def encode(self, text: str) -> list[int]:
        if self._is_hf_fast:
            return list(self._tok.encode(text, add_special_tokens=False).ids)
        return list(self._tok.encode(text, add_special_tokens=False))

    def decode(self, ids: list[int]) -> str:
        if self._is_hf_fast:
            return str(self._tok.decode(ids, skip_special_tokens=False))
        return str(self._tok.decode(ids, skip_special_tokens=False))
