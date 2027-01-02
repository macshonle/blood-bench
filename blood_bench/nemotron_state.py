"""Differentiable state adapters for Nemotron-H without replacing the model's scan.

For fixed mixer input, the difference made by an initial state is exactly
exp(A * sum(dt)) * S0. Add its contraction with C, and the persistent O @ C,
to the scan output before the model's gated normalization. This avoids
materializing a [batch, tokens, heads, head_dim, state_size] recurrence.
"""
from __future__ import annotations

import inspect
from contextlib import ExitStack
from copy import copy
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .nemotron_hooks import (
    Mamba2SiteSpec,
    NemotronMamba2Mixer,
    TinyNemotronMamba2Model,
    _get_layers,
    discover_mamba2_sites,
)


class _StateReadout(nn.Module):
    """Per-forward hooks on the native HF projection and pre-gate readout."""

    def __init__(
        self,
        mixer: nn.Module,
        site: Mamba2SiteSpec,
        s0: torch.Tensor | None,
        offset: torch.Tensor | None,
        cache: Any,
    ) -> None:
        super().__init__()
        self.site = site
        self.s0 = s0
        self.offset = offset
        self.cache = cache
        self.mixer = mixer
        self.projection: torch.Tensor | None = None
        self.called = False
        self.tail = None
        if isinstance(mixer, NemotronMamba2Mixer):
            return
        if type(mixer).__name__ != "NemotronHMamba2Mixer" or not all(
            hasattr(mixer, name) for name in (
                "conv1d", "in_proj", "norm", "A_log", "dt_bias", "n_groups", "time_step_limit"
            )
        ):
            raise NotImplementedError(f"Unsupported Mamba-2 mixer at {site.key}: {type(mixer).__name__}")
        groups = mixer.n_groups
        h, d, n = site.shape
        channels = h * d + 2 * groups * n
        if (
            groups < 1 or h % groups or mixer.conv1d.groups != channels
            or mixer.in_proj.out_features != h * d + channels + h
            or getattr(mixer, "activation", None) not in ("silu", "swish")
            or mixer.conv1d.stride != (1,) or mixer.conv1d.dilation != (1,)
        ):
            raise NotImplementedError(f"Unsupported Mamba-2 projection or convolution at {site.key}")
        if cache is not None:
            if torch.is_grad_enabled():
                raise NotImplementedError("Use cache=None for differentiable HF state training")
            if not all(hasattr(cache, attr) for attr in ("get_conv_state", "get_recurrent_state")):
                raise NotImplementedError("HF cached state injection requires a DynamicCache with recurrent states")
            if getattr(cache, "is_recording_past", lambda _: False)(site.layer_idx):
                raise NotImplementedError("Speculative rollback caches are unsupported with Mamba-2 states")
            if cache.get_recurrent_state(site.layer_idx) is not None:
                # The cache already contains the surviving part of S0.
                self.s0 = None
                previous = cache.get_conv_state(site.layer_idx)
                if previous is None:
                    raise ValueError(f"Incomplete convolution cache at {site.key}")
                width = mixer.conv1d.kernel_size[0] - 1
                if width:
                    self.tail = previous[:, -groups * n:, -width:].clone()

    def install(self, layers: nn.ModuleList, stack: ExitStack) -> None:
        if not torch.is_grad_enabled():
            self._install_hooks(stack)
            return
        # A checkpoint retains the callable it must replay (the mixer, or
        # HF's enclosing block.forward). Give both a per-forward binding to
        # this adapter. Only copy the module registry, never the weights.
        index = self.site.layer_idx
        block = copy(layers[index])
        block._modules = block._modules.copy()
        block.mixer = self
        stack.callback(layers.__setitem__, index, layers[index])
        layers[index] = block

    def forward(self, *args, **kwargs):
        # PyTorch can interrupt recomputation as soon as the last required
        # tensor is saved. Release both hooks and partial captures on exit.
        with ExitStack() as stack:
            stack.callback(setattr, self, "projection", None)
            self._install_hooks(stack)
            return self.mixer(*args, **kwargs)

    def _install_hooks(self, stack: ExitStack) -> None:
        if isinstance(self.mixer, NemotronMamba2Mixer):
            # The native fixture may sit behind an HF-shaped forward() that
            # doesn't accept any state kwargs. Inject at its mixer directly.
            handle = self.mixer.register_forward_pre_hook(self._inject, with_kwargs=True)
            stack.callback(handle.remove)
        else:
            # HF's fused training kernel includes the gated norm and skips its
            # hooks. Select the decomposed path only on this dropout-free
            # mixer, preserving gradients and all other modules' training mode.
            if self.mixer.training:
                stack.callback(setattr, self.mixer, "training", True)
                self.mixer.training = False
            stack.callback(self.mixer.in_proj.register_forward_hook(self._capture).remove)
            stack.callback(self.mixer.norm.register_forward_pre_hook(self._readout).remove)

    def _inject(self, module, args, kwargs):
        self.called = True
        return args, dict(kwargs, s0=self.s0, s_offset=self.offset)

    def _capture(self, module, args, projected):
        self.projection = projected

    def _readout(self, module, args):
        projected, self.projection = self.projection, None
        if projected is None or not args:
            raise NotImplementedError(f"Unexpected projection/readout sequence at {self.site.key}")
        self.called = True
        if self.s0 is None and self.offset is None:
            return
        h, d, n = self.site.shape
        batch, length = projected.shape[:2]
        groups = self.mixer.n_groups
        conv = self.mixer.conv1d
        # C is the last group of convolution channels before dt. The depthwise
        # kernel lets us recover only that slice, including cached left context.
        width = groups * n
        c = projected[..., -h - width:-h].transpose(1, 2)
        if self.tail is not None:
            c = torch.cat((self.tail, c), dim=-1)
        else:
            c = F.pad(c, (conv.kernel_size[0] - 1, 0))
        bias = conv.bias[-width:] if conv.bias is not None else None
        c = F.silu(F.conv1d(c, conv.weight[-width:], bias, groups=width))
        c = c.transpose(1, 2).reshape(batch, length, groups, n).float()

        def contract(state: torch.Tensor) -> torch.Tensor:
            grouped = state.float().reshape(groups, h // groups, d, n)
            return torch.einsum("btgn,gkdn->btgkd", c, grouped).reshape(batch, length, h, d)

        delta = 0
        if self.s0 is not None:
            dt = F.softplus(projected[..., -h:].float() + self.mixer.dt_bias.float())
            lo, hi = self.mixer.time_step_limit
            elapsed = dt.clamp(min=lo, max=hi).cumsum(dim=1)
            survival = torch.exp(-elapsed * self.mixer.A_log.float().exp())
            delta = contract(self.s0) * survival.unsqueeze(-1)
            if self.cache is not None:
                state = self.cache.get_recurrent_state(self.site.layer_idx)
                if state is None or tuple(state.shape) != (batch, h, d, n):
                    raise NotImplementedError("HF scan did not update its recurrent cache")
                state.add_(self.s0 * survival[:, -1, :, None, None])
        if self.offset is not None:
            delta = delta + contract(self.offset)
        scan = args[0]
        if scan.shape not in ((batch, length, h * d), (batch * length, h * d)):
            raise NotImplementedError(f"Unexpected scan shape {scan.shape} at {self.site.key}")
        return (scan + delta.reshape_as(scan).to(scan.dtype), *args[1:])


def forward_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    s0: dict[str, torch.Tensor] | None = None,
    s_offset: dict[str, torch.Tensor] | None = None,
    cache: Any | None = None,
    logits_to_keep: int | None = None,
) -> torch.Tensor:
    """Apply states to every mixer invocation and optionally return only the last N logits."""
    adapters = []
    if s0 is not None or s_offset is not None:
        layers = _get_layers(model)
        sites = discover_mamba2_sites(model)
        if not sites:
            raise ValueError("Cannot apply recurrent states without Nemotron Mamba-2 sites")
        for component, tensors in (("s0", s0), ("s_offset", s_offset)):
            if tensors is None:
                continue
            if set(tensors) != {site.key for site in sites}:
                raise ValueError(f"{component} site keys do not match model")
            for site in sites:
                if tuple(tensors[site.key].shape) != site.shape:
                    raise ValueError(f"{component} shape mismatch at {site.key}")
        for site in sites:
            adapters.append(_StateReadout(
                layers[site.layer_idx].mixer, site,
                s0[site.key] if s0 is not None else None,
                s_offset[site.key] if s_offset is not None else None, cache,
            ))
    kwargs: dict[str, Any] = {}
    tiny = isinstance(model, TinyNemotronMamba2Model) or isinstance(
        getattr(model, "backbone", None), TinyNemotronMamba2Model
    )
    if logits_to_keep is not None and not tiny:
        kwargs["logits_to_keep"] = logits_to_keep
    params = inspect.signature(model.forward).parameters
    if "use_cache" in params:
        kwargs["use_cache"] = cache is not None
    if cache is not None:
        cache_key = next((key for key in ("cache", "cache_params", "past_key_values") if key in params), None)
        if cache_key is None and isinstance(getattr(model, "backbone", None), TinyNemotronMamba2Model):
            cache_key = "cache"
        if not cache_key:
            raise NotImplementedError("Model does not expose a supported recurrent cache argument")
        kwargs[cache_key] = cache

    with ExitStack() as stack:
        for adapter in adapters:
            adapter.install(layers, stack)
        output = model(input_ids=input_ids, **kwargs)
    missed = [adapter.site.key for adapter in adapters if not adapter.called]
    if missed:
        raise NotImplementedError(f"Requested state injection bypassed by mixer(s) {missed}")
    logits = output.logits if hasattr(output, "logits") else output
    if tiny and logits_to_keep is not None:
        logits = logits[:, -logits_to_keep:, :]
    if torch.is_grad_enabled() and not logits.requires_grad and any(
        state.requires_grad for tensors in (s0, s_offset) if tensors for state in tensors.values()
    ):
        raise ValueError("The model detached trainable recurrent states from its output")
    return logits
