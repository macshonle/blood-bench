#!/usr/bin/env python3
"""Inspect per-site norms, head concentration, SVD effective rank, and cosine similarity
for Dory 2.0 (`p15..p38`) or Nemotron Mamba-2 (`m*`) `S0` / `O` safetensors adapters.

Uses only stdlib + NumPy (no PyTorch required), so it runs on both macOS and Linux.

Usage:
    uv run python scripts/inspect_s0.py runs/wave1/adapters/s0_blood.safetensors
    uv run python scripts/inspect_s0.py runs/wave1/adapters/s0_blood.safetensors \
        --compare runs/wave1/adapters/s0_snapshot.safetensors
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Allow direct invocation from repo root without installing editable package.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blood_bench.dory_server import load_safetensors_with_meta


def _extract_state_tensors(path: Path, component: str = "auto") -> tuple[dict[str, np.ndarray], dict[str, str], str]:
    raw_map, meta = load_safetensors_with_meta(path)
    kind = meta.get("adapter_kind", "")

    has_s0 = any(k.startswith("s0.") and len(shape) == 3 for k, (shape, _) in raw_map.items())
    has_off = any(k.startswith("s_offset.") and len(shape) == 3 for k, (shape, _) in raw_map.items())
    if component not in ("auto", "s0", "s_offset"):
        raise ValueError(f"Unknown state component {component!r}")
    if component != "auto":
        present = has_s0 if component == "s0" else has_off
        standalone = kind == component and not (has_s0 or has_off)
        if not (present or standalone):
            raise ValueError(f"No {component} component in {path} (adapter_kind={kind!r})")
    resolved = component
    if component == "auto":
        if has_s0:
            resolved = "s0"
        elif has_off:
            resolved = "s_offset"
        else:
            resolved = kind or "state"

    selected: dict[str, np.ndarray] = {}
    for k, (shape, buf) in raw_map.items():
        if len(shape) != 3:
            continue
        if k.startswith("lora."):
            continue
        if resolved == "s0" and has_s0:
            if not k.startswith("s0."):
                continue
            site = k[len("s0.") :]
        elif resolved == "s_offset" and has_off:
            if not k.startswith("s_offset."):
                continue
            site = k[len("s_offset.") :]
        else:
            if k.startswith("s0."):
                site = k[len("s0.") :]
            elif k.startswith("s_offset."):
                site = k[len("s_offset.") :]
            else:
                site = k
        selected[site] = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()

    if not selected:
        raise ValueError(f"No 3D state tensors found in {path} (component={component!r}, adapter_kind={kind!r})")
    return selected, meta, resolved


def _site_sort_key(name: str) -> tuple[str, int, str]:
    prefix = name[:1]
    rest = name[1:]
    if rest.isdigit():
        return (prefix, int(rest), name)
    return (prefix, 10**9, name)


def _effective_rank_and_k90(mat: np.ndarray) -> tuple[float, int]:
    """Return (Shannon-entropy effective rank, min rank for 90% Frobenius energy)."""
    s = np.linalg.svd(mat, compute_uv=False)
    e = s * s
    total = float(e.sum())
    if total <= 0.0:
        return 0.0, 0
    p = e / total
    nz = p[p > 1e-12]
    ent = -float(np.sum(nz * np.log(nz)))
    erank = math.exp(ent)
    cum = np.cumsum(p)
    k90 = int(np.searchsorted(cum, 0.90) + 1)
    return erank, k90


def analyze_site(arr: np.ndarray, ref: np.ndarray | None = None) -> dict[str, Any]:
    hv, dv, dk = arr.shape
    frob = float(np.linalg.norm(arr))
    rms = frob / math.sqrt(arr.size) if arr.size else 0.0
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0

    # Per-head energy concentration
    head_norms = np.linalg.norm(arr.reshape(hv, -1), axis=1)
    head_e = head_norms * head_norms
    total_e = float(head_e.sum())
    if total_e > 0.0:
        sorted_e = np.sort(head_e)[::-1]
        n10 = max(1, math.ceil(0.10 * hv))
        n25 = max(1, math.ceil(0.25 * hv))
        top10_pct = 100.0 * float(sorted_e[:n10].sum()) / total_e
        top25_pct = 100.0 * float(sorted_e[:n25].sum()) / total_e
        max_h = float(head_norms.max())
        active_heads = int(np.sum(head_norms >= 0.10 * max_h))
    else:
        top10_pct = 0.0
        top25_pct = 0.0
        active_heads = 0

    # Mean per-head SVD effective rank across active heads (shape [dv, dk], max rank = min(dv, dk)).
    eranks: list[float] = []
    k90s: list[int] = []
    for h in range(hv):
        if head_norms[h] <= 1e-12:
            continue
        er, k90 = _effective_rank_and_k90(arr[h])
        eranks.append(er)
        k90s.append(k90)

    mean_erank = float(np.mean(eranks)) if eranks else 0.0
    mean_k90 = float(np.mean(k90s)) if k90s else 0.0

    row: dict[str, Any] = {
        "shape": [hv, dv, dk],
        "frob": round(frob, 4),
        "rms": round(rms, 6),
        "max_abs": round(max_abs, 5),
        "active_heads": active_heads,
        "num_heads": hv,
        "top10_energy_pct": round(top10_pct, 1),
        "top25_energy_pct": round(top25_pct, 1),
        "mean_head_erank": round(mean_erank, 2),
        "mean_head_k90": round(mean_k90, 2),
        "max_head_rank": min(dv, dk),
    }

    if ref is not None and ref.shape == arr.shape:
        ref_frob = float(np.linalg.norm(ref))
        if frob > 0.0 and ref_frob > 0.0:
            cos = float(np.dot(arr.ravel(), ref.ravel()) / (frob * ref_frob))
            ratio = frob / ref_frob
        else:
            cos = 0.0
            ratio = 0.0
        row["cos_vs_compare"] = round(cos, 4)
        row["norm_ratio"] = round(ratio, 3)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect per-site norms, head concentration, and SVD rank of S0/O adapters.")
    ap.add_argument("adapter", type=Path, help="Path to .safetensors adapter (s0, s_offset, or bundle)")
    ap.add_argument("--compare", type=Path, default=None, help="Optional second .safetensors to compute cosine similarity against")
    ap.add_argument("--component", choices=["auto", "s0", "s_offset"], default="auto", help="Which 3D component to inspect in a bundle")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of a Markdown table")
    args = ap.parse_args(argv)

    tensors, meta, resolved = _extract_state_tensors(args.adapter, component=args.component)
    comp_tensors: dict[str, np.ndarray] = {}
    if args.compare is not None:
        comp_tensors, _, _ = _extract_state_tensors(args.compare, component=args.component)

    sites = sorted(tensors.keys(), key=_site_sort_key)
    rows: dict[str, dict[str, Any]] = {}
    for site in sites:
        rows[site] = analyze_site(tensors[site], comp_tensors.get(site))

    total_params = sum(int(t.size) for t in tensors.values())
    total_frob = math.sqrt(sum(float(np.sum(t * t)) for t in tensors.values()))
    summary: dict[str, Any] = {
        "adapter": str(args.adapter),
        "component": resolved,
        "compare": str(args.compare) if args.compare else None,
        "metadata": meta,
        "num_sites": len(sites),
        "total_params": total_params,
        "fp32_mib": round(total_params * 4 / (1024 * 1024), 3),
        "total_frob": round(total_frob, 4),
        "mean_top10_energy_pct": round(float(np.mean([r["top10_energy_pct"] for r in rows.values()])), 1),
        "mean_top25_energy_pct": round(float(np.mean([r["top25_energy_pct"] for r in rows.values()])), 1),
        "mean_head_erank": round(float(np.mean([r["mean_head_erank"] for r in rows.values()])), 2),
        "mean_head_k90": round(float(np.mean([r["mean_head_k90"] for r in rows.values()])), 2),
        "sites": rows,
    }
    if comp_tensors:
        cos_vals = [r["cos_vs_compare"] for r in rows.values() if "cos_vs_compare" in r]
        if cos_vals:
            summary["mean_cos_vs_compare"] = round(float(np.mean(cos_vals)), 4)

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print(
        f"# State Adapter Inspection: {args.adapter.name} (component: {resolved})\n"
        f"Sites: {summary['num_sites']} | Params: {total_params:,} FP32 ({summary['fp32_mib']} MiB) | "
        f"Total ||S||_F: {summary['total_frob']}"
    )
    if args.compare:
        print(f"Compared against: {args.compare.name} (mean cosine: {summary.get('mean_cos_vs_compare', 'n/a')})")
    print()

    if comp_tensors:
        print("| Site | ||S||_F | RMS | Active heads (>=10%) | Top-10% head E | Top-25% head E | Mean head erank | k90 | Cos | Norm ratio |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for site in sites:
            r = rows[site]
            print(
                f"| `{site}` | {r['frob']:.3f} | {r['rms']:.5f} | {r['active_heads']}/{r['num_heads']} | "
                f"{r['top10_energy_pct']:.1f}% | {r['top25_energy_pct']:.1f}% | "
                f"{r['mean_head_erank']:.2f}/{r['max_head_rank']} | {r['mean_head_k90']:.1f} | "
                f"{r.get('cos_vs_compare', 0.0):.4f} | {r.get('norm_ratio', 0.0):.2f}x |"
            )
    else:
        print("| Site | ||S||_F | RMS | Active heads (>=10%) | Top-10% head E | Top-25% head E | Mean head erank | k90 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for site in sites:
            r = rows[site]
            print(
                f"| `{site}` | {r['frob']:.3f} | {r['rms']:.5f} | {r['active_heads']}/{r['num_heads']} | "
                f"{r['top10_energy_pct']:.1f}% | {r['top25_energy_pct']:.1f}% | "
                f"{r['mean_head_erank']:.2f}/{r['max_head_rank']} | {r['mean_head_k90']:.1f} |"
            )

    print(
        f"\nMean across sites: top-10% heads hold **{summary['mean_top10_energy_pct']}%** energy "
        f"(top-25%: **{summary['mean_top25_energy_pct']}%**), mean per-head effective rank "
        f"**{summary['mean_head_erank']}** (90% energy in **{summary['mean_head_k90']}** singular values)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
