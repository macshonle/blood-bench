"""Self-contained MIT Mamba-2 recurrent-state (`S0` / `O`) & layer-disjoint LoRA hooks for Nemotron 3 Nano.

Targets `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (`NemotronHForCausalLM`,
52 layers: 23 Mamba-2 `M`, 23 MoE `E`, 6 Full Attention `*`, with
`mamba_num_heads=64`, `mamba_head_dim=64`, `ssm_state_size=128`, `n_groups=8`).

Provides:
- `NemotronMamba2Config` and `TinyNemotronMamba2Model`: deterministic local
  fixture matching Hugging Face `NemotronH` module layout (`layers[i].mixer`,
  `A_log`, `D`, `dt_bias`, `conv1d`, `in_proj`, `out_proj`) so all Mamba-2 `S0`,
  `O` (`s_offset`), cache, and LoRA-placement logic is verified locally before
  using 96 GB RTX PRO 6000 compute.
- `discover_mamba2_sites(model)` and `iter_nemotron_lora_targets(model, ...)`:
  introspects either `TinyNemotronMamba2Model` or a live HF `NemotronHForCausalLM`
  to locate Mamba-2 sites and layer-disjoint LoRA targets in attention and
  shared MoE/MLP linear projections.
- `NemotronStateAdapter`: holds FP32 `S0` (`m{idx}`) and/or `O` (`s_offset`,
  `m{idx}`) parameters of shape `(num_heads, head_dim, ssm_state_size)`, with
  safetensors serialization compatible with `blood_bench.dory_train`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .dory_server import load_safetensors_with_meta
from .dory_train import save_safetensors_f32

# Official 52-layer pattern for nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16:
# 23 Mamba-2 ('M'), 23 MoE ('E'), 6 Full Attention ('*').
NEMOTRON_3_NANO_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
_PATTERN_KIND = {"M": "mamba", "E": "moe", "*": "attention", "-": "mlp"}


@dataclass(frozen=True)
class NemotronMamba2Config:
    vocab_size: int = 131072
    hidden_size: int = 2688
    intermediate_size: int = 1856
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    mamba_num_heads: int = 64
    mamba_head_dim: int = 64
    ssm_state_size: int = 128
    n_groups: int = 8
    conv_kernel: int = 4
    rms_norm_eps: float = 1e-5
    hybrid_override_pattern: str = NEMOTRON_3_NANO_PATTERN

    @property
    def num_hidden_layers(self) -> int:
        return len(self.hybrid_override_pattern)

    @property
    def mamba_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, c in enumerate(self.hybrid_override_pattern) if c == "M")

    @property
    def state_params_per_layer(self) -> int:
        return self.mamba_num_heads * self.mamba_head_dim * self.ssm_state_size

    @property
    def total_state_params(self) -> int:
        return len(self.mamba_layer_indices) * self.state_params_per_layer

    @classmethod
    def tiny(cls) -> "NemotronMamba2Config":
        """Compact deterministic local fixture exercising M, E, and * blocks."""
        return cls(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            mamba_num_heads=4,
            mamba_head_dim=8,
            ssm_state_size=16,
            n_groups=2,
            conv_kernel=4,
            hybrid_override_pattern="MEM*EM",
        )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    inv = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (x.float() * inv * weight.float()).to(x.dtype)


class NemotronHybridCache:
    """Per-layer Mamba-2 `(conv_state, ssm_state)` + Attention `(k, v)` cache."""

    def __init__(self, num_layers: int) -> None:
        self.conv_states: list[torch.Tensor | None] = [None] * num_layers
        self.ssm_states: list[torch.Tensor | None] = [None] * num_layers
        self.key_cache: list[torch.Tensor | None] = [None] * num_layers
        self.value_cache: list[torch.Tensor | None] = [None] * num_layers


class NemotronMamba2Mixer(nn.Module):
    """Pure-PyTorch Mamba-2 mixer with native `S0` (initial state) and `O` (`s_offset`) hooks.

    Recurrence per head $h$, token $t$:
        $S_t = \\exp(\\Delta_t A_h) S_{t-1} + \\Delta_t (x_t \\otimes B_t)$
        $y_t = (S_t + O_h) C_t + D_h x_t$
    where $A_h = -\\exp(A_{\\log,h}) < 0$ is uniform scalar decay per head.
    """

    def __init__(self, cfg: NemotronMamba2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.mamba_num_heads
        self.head_dim = cfg.mamba_head_dim
        self.ssm_state_size = cfg.ssm_state_size
        self.n_groups = cfg.n_groups
        self.conv_kernel_size = cfg.conv_kernel
        self.intermediate_size = self.num_heads * self.head_dim
        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size
        self.eps = cfg.rms_norm_eps

        proj_size = self.intermediate_size + self.conv_dim + self.num_heads
        self.in_proj = nn.Linear(cfg.hidden_size, proj_size, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=True,
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_heads))
        self.D = nn.Parameter(torch.ones(self.num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_heads))
        self.norm_weight = nn.Parameter(torch.ones(self.intermediate_size))
        self.out_proj = nn.Linear(self.intermediate_size, cfg.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        cache: NemotronHybridCache | None = None,
        s0: torch.Tensor | None = None,
        s_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length, _ = hidden_states.shape
        h, d, n, g = self.num_heads, self.head_dim, self.ssm_state_size, self.n_groups

        projected = self.in_proj(hidden_states)
        gate, conv_xbc, dt_raw = torch.split(
            projected,
            (self.intermediate_size, self.conv_dim, h),
            dim=-1,
        )

        keep = self.conv_kernel_size - 1
        if cache is not None and cache.conv_states[self.layer_idx] is not None:
            prev_tail = cache.conv_states[self.layer_idx]
            assert prev_tail is not None
            conv_in = torch.cat((prev_tail, conv_xbc), dim=1)
        else:
            pad = conv_xbc.new_zeros((batch, keep, self.conv_dim))
            conv_in = torch.cat((pad, conv_xbc), dim=1)
        if cache is not None:
            # At batch size one the slice is already contiguous and retains the full prefill.
            cache.conv_states[self.layer_idx] = conv_in[:, -keep:, :].clone()

        xbc = F.silu(self.conv1d(conv_in.transpose(1, 2)).transpose(1, 2))
        x_raw, b_raw, c_raw = torch.split(
            xbc,
            (self.intermediate_size, g * n, g * n),
            dim=-1,
        )
        x = x_raw.reshape(batch, length, h, d).float()
        b_mat = b_raw.reshape(batch, length, g, n).repeat_interleave(h // g, dim=2).float()
        c_mat = c_raw.reshape(batch, length, g, n).repeat_interleave(h // g, dim=2).float()

        dt = F.softplus(dt_raw.float() + self.dt_bias.float())  # [B, T, H]
        a_neg = -torch.exp(self.A_log.float())  # [H] < 0
        decay = torch.exp(dt * a_neg[None, None, :])  # [B, T, H] in (0, 1)

        if cache is not None and cache.ssm_states[self.layer_idx] is not None:
            state = cache.ssm_states[self.layer_idx]
            assert state is not None
            if state.shape[0] != batch:
                state = state.expand(batch, -1, -1, -1).contiguous()
        elif s0 is not None:
            t0 = s0.to(device=hidden_states.device, dtype=torch.float32)
            state = t0.unsqueeze(0).expand(batch, -1, -1, -1) if t0.ndim == 3 else t0
        else:
            state = hidden_states.new_zeros((batch, h, d, n), dtype=torch.float32)

        outputs: list[torch.Tensor] = []
        for t in range(length):
            # Uniform scalar decay per head: S_t = alpha_t * S_{t-1} + dt_t * (x_t (x) B_t)
            alpha_t = decay[:, t, :, None, None]
            dt_t = dt[:, t, :, None, None]
            update = dt_t * (x[:, t, :, :, None] * b_mat[:, t, :, None, :])
            state = state * alpha_t + update
            # Readout y_t = S_t C_t + D * x_t
            y_t = (state * c_mat[:, t, :, None, :]).sum(-1) + self.D.float()[None, :, None] * x[:, t]
            outputs.append(y_t)
        y = torch.stack(outputs, dim=1)  # [B, T, H, D]

        if cache is not None:
            cache.ssm_states[self.layer_idx] = state

        if s_offset is not None:
            # Non-decaying readout offset: O [H, D, N] contracted with C_t [B, T, H, N].
            y = y + torch.einsum("bthn,hdn->bthd", c_mat, s_offset.float())

        y_flat = y.reshape(batch, length, self.intermediate_size)
        gated = y_flat * F.silu(gate.float())
        normed = _rms_norm(gated, self.norm_weight, self.eps).to(hidden_states.dtype)
        return self.out_proj(normed)


class _NemotronAttention(nn.Module):
    def __init__(self, cfg: NemotronMamba2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.nh = cfg.num_attention_heads
        self.nkv = cfg.num_key_value_heads
        self.d = cfg.head_dim
        self.groups = self.nh // self.nkv
        w = cfg.hidden_size
        self.q_proj = nn.Linear(w, self.nh * self.d, bias=False)
        self.k_proj = nn.Linear(w, self.nkv * self.d, bias=False)
        self.v_proj = nn.Linear(w, self.nkv * self.d, bias=False)
        self.o_proj = nn.Linear(self.nh * self.d, w, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cache: NemotronHybridCache | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).reshape(b, t, self.nh, self.d).transpose(1, 2)
        k = self.k_proj(x).reshape(b, t, self.nkv, self.d).transpose(1, 2)
        v = self.v_proj(x).reshape(b, t, self.nkv, self.d).transpose(1, 2)
        if cache is not None:
            if cache.key_cache[self.layer_idx] is not None:
                pk = cache.key_cache[self.layer_idx]
                pv = cache.value_cache[self.layer_idx]
                assert pk is not None and pv is not None
                k = torch.cat((pk, k), dim=2)
                v = torch.cat((pv, v), dim=2)
            cache.key_cache[self.layer_idx] = k
            cache.value_cache[self.layer_idx] = v
        k_rep = k.repeat_interleave(self.groups, dim=1)
        v_rep = v.repeat_interleave(self.groups, dim=1)
        total = k_rep.shape[2]
        if t == 1:
            y = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
        elif total == t:
            y = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
        else:
            past = total - t
            mask = torch.arange(total, device=x.device)[None, :] <= torch.arange(past, total, device=x.device)[:, None]
            y = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)
        return self.o_proj(y.transpose(1, 2).reshape(b, t, -1))


class _NemotronMoEMLP(nn.Module):
    """Lightweight non-gated relu^2 MLP stand-in for MoE (`E`) blocks in local fixtures."""

    def __init__(self, cfg: NemotronMamba2Config) -> None:
        super().__init__()
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).square())


class _NemotronBlock(nn.Module):
    def __init__(self, cfg: NemotronMamba2Config, idx: int) -> None:
        super().__init__()
        self.layer_idx = idx
        self.block_type = _PATTERN_KIND[cfg.hybrid_override_pattern[idx]]
        self.norm_weight = nn.Parameter(torch.ones(cfg.hidden_size))
        self.eps = cfg.rms_norm_eps
        if self.block_type == "mamba":
            self.mixer: nn.Module = NemotronMamba2Mixer(cfg, idx)
        elif self.block_type == "attention":
            self.mixer = _NemotronAttention(cfg, idx)
        else:
            self.mixer = _NemotronMoEMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cache: NemotronHybridCache | None = None,
        s0: torch.Tensor | None = None,
        s_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = _rms_norm(x, self.norm_weight, self.eps)
        if self.block_type == "mamba":
            branch = self.mixer(h, cache=cache, s0=s0, s_offset=s_offset)
        elif self.block_type == "attention":
            branch = self.mixer(h, cache=cache)
        else:
            branch = self.mixer(h)
        return x + branch


class TinyNemotronMamba2Model(nn.Module):
    """Deterministic local Nemotron-H Mamba-2 + MoE + Attention fixture for pre-cloud tests."""

    def __init__(self, cfg: NemotronMamba2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(_NemotronBlock(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm_f_weight = nn.Parameter(torch.ones(cfg.hidden_size))
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    def make_cache(self, s0: dict[str, torch.Tensor] | None = None) -> NemotronHybridCache:
        cache = NemotronHybridCache(self.cfg.num_hidden_layers)
        if s0 is not None:
            for idx in self.cfg.mamba_layer_indices:
                key = f"m{idx}"
                if key in s0:
                    t = s0[key].to(device=self.device, dtype=torch.float32)
                    cache.ssm_states[idx] = t.unsqueeze(0).clone() if t.ndim == 3 else t.clone()
        return cache

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        cache: NemotronHybridCache | None = None,
        s0: dict[str, torch.Tensor] | None = None,
        s_offset: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for idx, layer in enumerate(self.layers):
            key = f"m{idx}"
            init_s0 = s0.get(key) if (s0 is not None and cache is None) else None
            off = s_offset.get(key) if s_offset is not None else None
            h = layer(h, cache=cache, s0=init_s0, s_offset=off)
        h = _rms_norm(h, self.norm_f_weight, self.cfg.rms_norm_eps)
        return self.lm_head(h)

    @classmethod
    def create(cls, seed: int = 0, cfg: NemotronMamba2Config | None = None) -> "TinyNemotronMamba2Model":
        resolved = cfg or NemotronMamba2Config.tiny()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls(resolved).float().eval()
        return model


@dataclass(frozen=True)
class Mamba2SiteSpec:
    layer_idx: int
    key: str
    num_heads: int
    head_dim: int
    ssm_state_size: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.num_heads, self.head_dim, self.ssm_state_size)

    @property
    def numel(self) -> int:
        return self.num_heads * self.head_dim * self.ssm_state_size


def _get_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "layers") and isinstance(model.layers, nn.ModuleList):
        return model.layers
    backbone = getattr(model, "backbone", None) or getattr(model, "model", None)
    if backbone is not None and hasattr(backbone, "layers") and isinstance(backbone.layers, nn.ModuleList):
        return backbone.layers
    raise ValueError("Could not locate `layers` ModuleList on Nemotron model")


def discover_mamba2_sites(model: nn.Module) -> list[Mamba2SiteSpec]:
    """Introspect a Nemotron-H / TinyNemotron model to find every Mamba-2 site and state shape."""
    sites: list[Mamba2SiteSpec] = []
    for idx, layer in enumerate(_get_layers(model)):
        mixer = getattr(layer, "mixer", None)
        if mixer is None:
            continue
        if getattr(layer, "block_type", "") == "mamba" or hasattr(mixer, "ssm_state_size"):
            num_heads = int(getattr(mixer, "num_heads", getattr(mixer, "mamba_num_heads", 0)))
            head_dim = int(getattr(mixer, "head_dim", getattr(mixer, "mamba_head_dim", 0)))
            state_size = int(getattr(mixer, "ssm_state_size", 0))
            if num_heads <= 0 or head_dim <= 0 or state_size <= 0:
                raise ValueError(f"Invalid Mamba-2 dimensions on layer {idx}: {(num_heads, head_dim, state_size)}")
            sites.append(
                Mamba2SiteSpec(
                    layer_idx=idx,
                    key=f"m{idx}",
                    num_heads=num_heads,
                    head_dim=head_dim,
                    ssm_state_size=state_size,
                )
            )
    return sites


def iter_nemotron_lora_targets(
    model: nn.Module,
    *,
    placement: str = "disjoint",
) -> list[str]:
    """Return dotted names of `nn.Linear` modules for Nemotron-H LoRA (`D`).

    Disjoint placement targets attention and shared MoE/MLP projections.
    Transformers 5.x packs routed experts into 3D parameters, which are
    intentionally excluded so the 12.06M parameter budget targets projections
    active on every token. Placement `all` also includes Mamba-2 `in_proj` and
    `out_proj` for overlap ablations.
    """
    if placement not in ("disjoint", "all"):
        raise ValueError(f"Unsupported LoRA placement: {placement!r}")
    mamba_indices = {s.layer_idx for s in discover_mamba2_sites(model)}
    attn_names = ("q_proj", "k_proj", "v_proj", "o_proj")
    mlp_names = ("up_proj", "down_proj", "gate_proj")
    mamba_names = ("in_proj", "out_proj")

    targets: list[str] = []
    for idx, layer in enumerate(_get_layers(model)):
        is_mamba = idx in mamba_indices
        for sub_name, mod in layer.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            leaf = sub_name.rsplit(".", 1)[-1]
            if is_mamba:
                if placement == "all" and leaf in mamba_names:
                    targets.append(f"layers.{idx}.{sub_name}")
            else:
                if leaf in attn_names or leaf in mlp_names:
                    targets.append(f"layers.{idx}.{sub_name}")
    return targets


class NemotronStateAdapter(nn.Module):
    """FP32 Mamba-2 `S0` and/or `O` (`s_offset`) adapter container with safetensors I/O."""

    def __init__(
        self,
        sites: list[Mamba2SiteSpec],
        *,
        use_s0: bool = False,
        use_o: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if not use_s0 and not use_o:
            raise ValueError("NemotronStateAdapter requires at least one of use_s0 or use_o")
        self.sites = tuple(sites)
        self.use_s0 = use_s0
        self.use_o = use_o
        self.s0 = nn.ParameterDict(
            {
                s.key: nn.Parameter(torch.zeros(s.shape, device=device, dtype=torch.float32))
                for s in sites
            }
            if use_s0
            else {}
        )
        self.s_offset = nn.ParameterDict(
            {
                s.key: nn.Parameter(torch.zeros(s.shape, device=device, dtype=torch.float32))
                for s in sites
            }
            if use_o
            else {}
        )

    @property
    def s0_dict(self) -> dict[str, torch.Tensor] | None:
        return dict(self.s0.items()) if self.use_s0 else None

    @property
    def o_dict(self) -> dict[str, torch.Tensor] | None:
        return dict(self.s_offset.items()) if self.use_o else None

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def fp32_mib(self) -> float:
        return round(self.num_parameters() * 4 / (1024 * 1024), 3)

    def save(self, path: Path, extra_meta: dict[str, str] | None = None) -> None:
        tensors: dict[str, torch.Tensor] = {}
        if self.use_s0 and self.use_o:
            kind = "bundle"
            for k, p in self.s0.items():
                tensors[f"s0.{k}"] = p
            for k, p in self.s_offset.items():
                tensors[f"s_offset.{k}"] = p
        elif self.use_s0:
            kind = "s0"
            tensors.update(self.s0.items())
        else:
            kind = "s_offset"
            tensors.update(self.s_offset.items())
        meta = {
            "family": "nemotron_h_mamba2",
            "adapter_kind": kind,
            "num_sites": str(len(self.sites)),
            **(extra_meta or {}),
        }
        save_safetensors_f32(path, tensors, metadata=meta)

    def load(self, path: Path) -> dict[str, str]:
        import numpy as np

        raw_map, meta = load_safetensors_with_meta(path)
        kind = meta.get("adapter_kind", "bundle" if (self.use_s0 and self.use_o) else ("s0" if self.use_s0 else "s_offset"))
        with torch.no_grad():
            for k, (shape, buf) in raw_map.items():
                arr = torch.from_numpy(np.frombuffer(buf, dtype=np.float32).reshape(shape).copy())
                if kind == "bundle":
                    if k.startswith("s0.") and self.use_s0:
                        sub = k[len("s0.") :]
                        self.s0[sub].copy_(arr.to(self.s0[sub].device))
                    elif k.startswith("s_offset.") and self.use_o:
                        sub = k[len("s_offset.") :]
                        self.s_offset[sub].copy_(arr.to(self.s_offset[sub].device))
                elif kind == "s0" and self.use_s0 and k in self.s0:
                    self.s0[k].copy_(arr.to(self.s0[k].device))
                elif kind == "s_offset" and self.use_o and k in self.s_offset:
                    self.s_offset[k].copy_(arr.to(self.s_offset[k].device))
        return meta
