"""Measure Dory S0 survival and teacher-forced Blood retention.

    uv run --with torch==2.7.1 --with numpy python scripts/measure_s0_decay.py --tiny

Seed every loop at token zero. Read the final loop (zero-based passes - 1)
after the prompt, before consuming any reference tokens. Keep that cache,
including full-attention KV, for the continuation. The first prediction is
the last prompt logit. Score the fenced TRAIN reference and chat terminator
in nats, as in Dory training. Positive NLL gain favors S0.

The CPU fixture uses ASCII token IDs in the tiny model's 128-token vocabulary.
Real runs use the checkpoint tokenizer and require explicitly tagged adapters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from contextlib import ExitStack
from pathlib import Path

from blood_bench.catalog import get_tasks
from blood_bench.dory_server import (
    DORY_GDP_SITES, MLXDoryBackend, TorchDoryBackend, load_safetensors_with_meta,
    make_mlx_cache, render_dory_chat,
)
from blood_bench.runner import PINNED_BLOOD_BUILD, PINNED_BLOOD_VERSION, build_messages, distractor_prefix
from blood_bench.schema import ContextMode, Split, Task
from blood_bench.supervision import encode_text
from blood_bench.telemetry import platform_info, utc_now_iso


MODES = ("no_anchor", "tiny_anchor")
SITES = tuple(f"p{i}" for i in DORY_GDP_SITES)


def train_probe() -> Task:
    task, = (t for t in get_tasks(Split.TRAIN) if t.id == "train-prefix-sums")
    if task.split is not Split.TRAIN or not task.reference_solution.strip():
        raise ValueError("Expected a TRAIN probe with a reference solution")
    return task


def prompt_ids(encode, task: Task, mode: str, distance: int) -> list[int]:
    """Splice exactly D IDs inside the first user turn, avoiding BPE boundary merges."""
    messages = build_messages(task, ContextMode(mode))
    chat = render_dory_chat(messages)
    start = chat.index(messages[1]["content"])
    # The archive generator rounds to complete lines. Extend short encodings
    # before slicing, preserving the runner's normal Dory prompts at 256..4096.
    budget = max(16, distance)
    archive = encode(distractor_prefix(budget)) if distance else []
    while len(archive) < distance:
        budget *= 2
        archive = encode(distractor_prefix(budget))
    return encode(chat[:start]) + archive[:distance] + encode(chat[start:])


def load_s0(path: Path, expected_shape: tuple[int, int, int]):
    """Read only explicit S0 sites. Standalone offsets share their shape and names."""
    import numpy as np

    raw, meta = load_safetensors_with_meta(path)
    if meta.get("family") != "dory2" or meta.get("adapter_kind") not in ("s0", "bundle"):
        raise ValueError(f"Expected family=dory2 and adapter_kind=s0 or bundle in {path}")
    if meta["adapter_kind"] == "bundle":
        raw = {k.removeprefix("s0."): v for k, v in raw.items() if k.startswith("s0.")}
    if set(raw) != set(SITES):
        raise ValueError(f"Missing or unexpected S0 sites in {path}, expected {SITES}")
    states = {}
    for key, (shape, buf) in raw.items():
        if shape != expected_shape:
            raise ValueError(f"S0 shape mismatch for {key} in {path}: got {shape}, expected {expected_shape}")
        array = np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite S0 tensor {key} in {path}")
        states[key] = array
    return states


class DoryProbe:
    """One frozen model, with fresh recurrent and attention caches for each run."""

    def __init__(self, model, backend, passes, chunk_size):
        self.model = model
        self.backend = backend
        self.loop = passes - 1
        self.chunk_size = chunk_size
        model.eval()
        model.set_loops(passes)
        if backend == "torch":
            import torch

            self.lib = torch
            self.cfg = model.cfg
            self.device = model.device
            self.dtype = model.embed_tokens.weight.dtype
        else:
            import mlx.core as mx

            self.lib = mx
            self.cfg = model.args
            self.device = mx.default_device()
            embedding = model.model.embed_tokens
            # Quantized embeddings store packed integer weights.
            self.dtype = getattr(embedding, "scales", embedding.weight).dtype
            self.plan, _ = model._cache_plan()

    def _cpu(self, tensor):
        import numpy as np

        if self.backend == "torch":
            return tensor.float().cpu().numpy().copy()
        return np.asarray(tensor.astype(self.lib.float32)).copy()

    def _step(self, ids, cache, *, prefill=False, discard=False):
        if self.backend == "torch":
            tokens = self.lib.tensor([ids], device=self.device, dtype=self.lib.long)
            logits = self.model(tokens, cache=cache, logits_start=-1 if prefill else None)
        else:
            mx = self.lib
            logits = self.model(mx.array([ids]), cache=cache)
            if prefill:
                logits = logits[:, -1:, :]
            # Evaluate cache updates even when the prompt logits are unused.
            mx.eval([entry.state for entry in cache], [] if discard else logits)
        return None if discard else self._cpu(logits[0])

    def _snapshot(self, cache):
        states = {}
        for site in DORY_GDP_SITES:
            if self.backend == "torch":
                state = cache.slots[site, self.loop].state
            else:
                state = cache[self.plan[site - 1, self.loop]][1]
            states[f"p{site}"] = self._cpu(state[0])
        return states

    def run(self, prompt, target, s0=None):
        import numpy as np

        if not prompt or not target:
            raise ValueError("Expected nonempty prompt and reference token IDs")
        if self.backend == "torch":
            seed = None if s0 is None else {k: self.lib.as_tensor(v, device=self.device) for k, v in s0.items()}
            cache = self.model.make_cache(s0=seed)
        else:
            seed = None if s0 is None else {k: self.lib.array(v) for k, v in s0.items()}
            cache = make_mlx_cache(self.model, seed)
        try:
            for i in range(0, len(prompt), self.chunk_size):
                end = i + self.chunk_size
                first = self._step(prompt[i:end], cache, prefill=True, discard=end < len(prompt))
            states = self._snapshot(cache)
            # Causal teacher forcing needs only T-1 inputs for T predictions.
            logits = [first]
            inputs = target[:-1]
            for i in range(0, len(inputs), self.chunk_size):
                logits.append(self._step(inputs[i:i + self.chunk_size], cache))
            return states, np.concatenate(logits)
        finally:
            del cache, seed
            if self.backend == "mlx":
                self.lib.clear_cache()


def state_metrics(frozen, seeded, s0):
    import numpy as np

    sites = {}
    for key in SITES:
        delta = (seeded[key] - frozen[key]).ravel()
        initial = s0[key].ravel()
        norm, change = float(np.linalg.norm(initial)), float(np.linalg.norm(delta))
        if not norm and change:
            raise ValueError(f"Undefined relative change at {key}: zero S0 norm with nonzero state delta")
        # The all-zero control has zero relative change. A zero vector has no direction.
        cosine = float(delta @ initial) / (norm * change) if norm and change else 0.0
        sites[key] = {"rel_state_l2": change / norm if norm else 0.0,
                      "state_cos_vs_s0": float(np.clip(cosine, -1, 1))}
    ratios = [s["rel_state_l2"] for s in sites.values()]
    return {
        "per_site": sites, "mean_rel_state_l2": statistics.mean(ratios),
        "median_rel_state_l2": statistics.median(ratios),
        "min_rel_state_l2": min(ratios), "max_rel_state_l2": max(ratios),
    }


def _log_softmax(logits):
    import numpy as np

    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _mean_kl(log_p, log_q):
    """Sum p log(p/q) + q - p, using expm1 near equality to avoid FP32 cancellation."""
    import numpy as np

    z = log_q - log_p
    p = np.exp(log_p)
    # For large positive z, exp(z) can overflow even with finite log probabilities.
    terms = np.where(z > 1, np.exp(log_q) - p * (1 + z), p * (np.expm1(np.minimum(z, 1)) - z))
    return terms.sum(axis=-1).mean()


def output_metrics(frozen, seeded, target):
    import numpy as np

    log_f, log_s = _log_softmax(frozen), _log_softmax(seeded)
    # Use a relative log mixture so identical FP32 distributions give exactly zero JS.
    log_m = log_f + (np.logaddexp(0, log_s - log_f) - np.log(np.float32(2)))
    positions = np.arange(len(target))
    nll_f = -log_f[positions, target].mean()
    nll_s = -log_s[positions, target].mean()
    return {
        "mean_kl_s0_vs_frozen": float(_mean_kl(log_s, log_f)),
        "mean_js_divergence": float(0.5 * (_mean_kl(log_s, log_m) + _mean_kl(log_f, log_m))),
        "mean_logit_l2": float(np.linalg.norm(seeded - frozen, axis=-1).mean()),
        "argmax_flip_rate": float((seeded.argmax(-1) != frozen.argmax(-1)).mean(dtype=np.float32)),
        "nll_frozen": float(nll_f), "nll_s0": float(nll_s), "nll_gain": float(nll_f - nll_s),
    }


def _load(args):
    import numpy as np

    if args.tiny:
        from blood_bench.dory_torch import DoryTorchModel

        model = DoryTorchModel.tiny(seed=args.seed)

        def encode(text):
            return list(text.encode("ascii"))
    else:
        if not args.model_dir.is_dir():
            raise FileNotFoundError(args.model_dir)
        backend = (MLXDoryBackend(args.model_dir) if args.backend == "mlx"
                   else TorchDoryBackend(str(args.model_dir), device=args.device))
        model = backend.model

        def encode(text):
            return encode_text(backend.tokenizer, text)

    runner = DoryProbe(model, args.backend, args.passes, args.prefill_chunk_size)
    cfg = runner.cfg
    shape = (cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim)
    adapters = {name: load_s0(path, shape) for name, path in args.s0}
    if not adapters:
        rng = np.random.default_rng(args.seed)
        adapters["synthetic"] = {k: rng.normal(0, 0.02, shape).astype("float32") for k in SITES}
    return runner, encode, adapters


def measure(args):
    started = utc_now_iso()
    runner, encode, adapters = _load(args)
    task = train_probe()
    target = encode(f"```blood\n{task.reference_solution.strip()}\n```<|im_end|>\n")
    report = {
        "started_utc": started, "platform": platform_info(), "tiny_fixture": args.tiny,
        "backend": args.backend, "backend_version": getattr(runner.lib, "__version__", None),
        "device": str(runner.device), "dtype": str(runner.dtype),
        "model": args.model_dir.name if args.model_dir else "synthetic CPU fixture",
        "passes": args.passes, "state_loop_index": runner.loop,
        "recurrent_kv_cache_mode": getattr(runner.cfg, "recurrent_kv_cache_mode", "per_loop"),
        "seed": args.seed, "prefill_chunk_size": args.prefill_chunk_size,
        "adapter_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in args.s0},
        "blood_version": PINNED_BLOOD_VERSION, "blood_build": PINNED_BLOOD_BUILD,
        "train_probe_task_id": task.id, "prompt_token_counts": {}, "target_token_count": len(target),
        "modes": args.modes, "distances": args.distances,
        "method": "Final loop GDP state after prompt. Teacher-forced fenced reference including "
                  "chat terminator on the same cache. FP32 full-vocabulary divergences and NLL in nats.",
        "measurements": [],
    }
    with ExitStack() as stack:
        if args.backend == "torch":
            stack.enter_context(runner.lib.inference_mode())
            if args.tiny:
                stack.callback(runner.lib.set_num_threads, runner.lib.get_num_threads())
                runner.lib.set_num_threads(1)
                report["torch_cpu_threads"] = runner.lib.get_num_threads()
        for mode in args.modes:
            counts = report["prompt_token_counts"][mode] = {}
            for distance in args.distances:
                prompt = prompt_ids(encode, task, mode, distance)
                counts[str(distance)] = len(prompt)
                frozen, baseline = runner.run(prompt, target)
                for name, s0 in adapters.items():
                    seeded, logits = runner.run(prompt, target, s0)
                    report["measurements"].append({
                        "adapter": name, "mode": mode, "distance": distance,
                        "prompt_token_count": len(prompt),
                        **state_metrics(frozen, seeded, s0),
                        **output_metrics(baseline, logits, target),
                    })
    return report


def _adapter(value: str) -> tuple[str, Path]:
    name, sep, path = value.partition("=")
    if not sep:
        name, path = Path(value).stem, value
    if not path or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise argparse.ArgumentTypeError("Expected [NAME=]PATH for --s0")
    return name, Path(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["torch", "mlx"], default="torch")
    parser.add_argument("--device", help="Torch device (auto CUDA or CPU)")
    parser.add_argument("--tiny", action="store_true", help="Use CPU fixture and synthetic S0 unless supplied")
    parser.add_argument("--model-dir", type=Path, help="Trusted local Dory checkpoint (dense or quantized on MLX)")
    parser.add_argument("--s0", type=_adapter, action="append", default=[], metavar="[NAME=]PATH",
                        help="Dory S0 or bundle safetensors, repeat for multiple adapters")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--distances", nargs="+", type=int, help="Distractor lengths in tokens")
    parser.add_argument("--passes", type=int, choices=range(1, 5))
    parser.add_argument("--prefill-chunk-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--out", type=Path, help="Write full metrics and provenance to JSON")
    args = parser.parse_args(argv)
    if args.tiny and (args.backend != "torch" or args.device not in (None, "cpu") or args.model_dir):
        parser.error("--tiny requires CPU Torch and no --model-dir")
    if not args.tiny and not (args.model_dir and args.s0):
        parser.error("Supply --model-dir and at least one --s0 or use --tiny")
    if args.backend == "mlx" and args.device:
        parser.error("--device applies to Torch only")
    args.passes = args.passes or (1 if args.tiny else 4)
    args.distances = args.distances or ([0, 8, 16] if args.tiny else [0, 256, 512, 1024, 2048, 4096])
    if min(args.distances) < 0 or args.prefill_chunk_size < 1:
        parser.error("Distances must be nonnegative and prefill chunk size must be positive")
    if len(dict(args.s0)) != len(args.s0):
        parser.error("Use unique --s0 labels, e.g. NAME=PATH")
    if len(set(args.modes)) != len(args.modes) or len(set(args.distances)) != len(args.distances):
        parser.error("Modes and distances must be unique")
    if args.out and (args.out.suffix != ".json"
                     or args.model_dir and args.out.resolve().is_relative_to(args.model_dir.resolve())
                     or any(args.out.resolve() == path.resolve() for _, path in args.s0)):
        parser.error("--out must be a JSON report path outside the model directory and distinct from adapters")

    report = measure(args)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print("| adapter | mode | distance | mean_rel_state_l2 | mean_kl | argmax_flip_rate | nll_frozen | nll_s0 | nll_gain |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["measurements"]:
        print("| {adapter} | {mode} | {distance} | {mean_rel_state_l2:.6g} | {mean_kl_s0_vs_frozen:.6g} | "
              "{argmax_flip_rate:.4f} | {nll_frozen:.6f} | {nll_s0:.6f} | {nll_gain:+.6g} |".format(**row))


if __name__ == "__main__":
    main()
