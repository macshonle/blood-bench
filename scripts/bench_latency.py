"""Dory single-stream model latency with matched, preallocated token IDs.

Smoke test on the public CPU fixture:
    uv run --with torch --with numpy python scripts/bench_latency.py --tiny

Defaults for real checkpoints are 512, 2048 and 4096 prompt tokens, 256
cached decode steps and four recurrent passes. The synthetic CPU fixture
uses lengths 4 and 8, three decode steps, one pass and one Torch thread.
Both use two warmups and seven measured trials per arm per prompt length.

Use a dense local checkpoint and the same adapters on both backends. Model
loading, adapter installation/merging, tokenization and sampling are excluded.
Fresh cache allocation and S0 seeding are included in prefill. Each decode
step consumes one fixed token on that same populated cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from blood_bench.dory_server import DORY_GDP_SITES, load_safetensors_with_meta, make_mlx_cache
from blood_bench.telemetry import platform_info, utc_now_iso


ARMS = ("frozen", "s0", "d_unmerged", "d_merged")


def summarize(values):
    """Use inclusive quartiles (linear interpolation within the observed range)."""
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Expected finite positive timing samples")
    q1, q3 = (statistics.quantiles(values, n=4, method="inclusive")[::2]
              if len(values) > 1 else (values[0], values[0]))
    return {"median": statistics.median(values), "q1": q1, "q3": q3, "iqr": q3 - q1}


def _component(path, kind):
    """Read the requested component, never inferring S0 from unlabelled offset tensors."""
    import numpy as np

    raw, meta = load_safetensors_with_meta(path)
    if meta.get("adapter_kind") not in (kind, "bundle") or meta.get("family", "dory2") != "dory2":
        raise ValueError(f"Expected a Dory {kind} checkpoint or bundle: {path}")
    prefix = kind + "."
    arrays = {}
    for key, (shape, buf) in raw.items():
        if meta["adapter_kind"] == "bundle" and not key.startswith(prefix):
            continue
        array = np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite adapter tensor {key}")
        arrays[key.removeprefix(prefix)] = array
    if not arrays:
        raise ValueError(f"No {kind} tensors in {path}")
    return arrays, meta


def load_adapters(s0_path, lora_path):
    states, _ = _component(s0_path, "s0")
    factors, meta = _component(lora_path, "lora")
    rank, alpha = int(meta["lora_rank"]), float(meta["lora_alpha"])
    if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid LoRA scaling")
    keys = {key.removesuffix(".lora_A") for key in factors if key.endswith(".lora_A")}
    if {k + s for k in keys for s in (".lora_A", ".lora_B")} != set(factors):
        raise ValueError("Incomplete LoRA pair or unexpected tensor")
    lora = {}
    for key in sorted(keys):
        a, b = factors[key + ".lora_A"], factors[key + ".lora_B"]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"LoRA rank mismatch for {key}")
        lora[key] = a, b, alpha / rank
    return states, lora


class _MLXLoRA:
    def __init__(self, base, a, b, scale):
        self.base, self.a, self.b, self.scale = base, a, b, scale

    def __call__(self, x):
        delta = (x @ self.a.astype(x.dtype).T) @ self.b.astype(x.dtype).T
        return self.base(x) + delta * self.scale


class DoryRunner:
    """Operate on one evaluation model. All per-arm overrides are reversible."""

    def __init__(self, backend, model, states, lora):
        self.model = model
        self.backend = backend
        if backend == "torch":
            import torch
            if model.training:
                raise ValueError("Benchmark requires model.eval()")
            self.lib = torch
            self.cfg = model.cfg
            self.dtype = model.embed_tokens.weight.dtype
            self.device = model.device
            self.layers = model.layers
        elif backend == "mlx":
            import mlx.core as mx
            self.lib = mx
            self.cfg = model.args
            self.dtype = model.model.embed_tokens.weight.dtype
            self.device = mx.default_device()
            self.layers = model.model.layers
            if not hasattr(model, "_cache_plan"):
                raise ValueError("Dory MLX must expose the per-loop cache plan for S0")
        else:
            raise ValueError(f"Unknown backend {backend}")
        expected = (self.cfg.linear_num_value_heads, self.cfg.linear_value_head_dim, self.cfg.linear_key_head_dim)
        if set(states) != {f"p{i}" for i in DORY_GDP_SITES} or any(tuple(t.shape) != expected for t in states.values()):
            raise ValueError(f"Missing or incompatible Dory S0 sites, expected {expected}")
        self.states = {k: self.array(v) for k, v in states.items()}
        if not lora:
            raise ValueError("No LoRA targets")
        self.lora = {}
        self.targets = {}
        for key, (a, b, scale) in lora.items():
            parts = key.split(".")
            if (len(parts) != 4 or parts[0] != "layers" or parts[2] != "mixer" or not parts[1].isdigit()
                    or parts[3] not in {"up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj",
                                        "z_proj", "out_proj"}):
                raise ValueError(f"Unexpected LoRA target {key}")
            idx = int(parts[1])
            if str(idx) != parts[1] or idx >= len(self.layers):
                raise ValueError(f"Unexpected LoRA layer {key}")
            mixer = self.layers[idx].mixer
            layer = getattr(mixer, parts[3], None)
            if layer is None or hasattr(layer, "scales"):
                raise ValueError(f"Expected dense, unquantized projection {key}")
            if tuple(layer.weight.shape) != (b.shape[0], a.shape[1]) or a.shape[0] != b.shape[1]:
                raise ValueError(f"LoRA shape mismatch for {key}")
            self.lora[key] = self.array(a), self.array(b), scale
            self.targets[key] = (mixer, parts[3], layer)
        if self.backend == "mlx":
            self.lib.eval(list(self.states.values()), [x for a, b, _ in self.lora.values() for x in (a, b)])

    def array(self, data):
        if self.backend == "torch":
            return self.lib.as_tensor(data, device=self.device)
        return self.lib.array(data)

    def sync(self):
        if self.backend == "mlx":
            self.lib.synchronize()
        elif self.device.type == "cuda":
            self.lib.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            self.lib.mps.synchronize()

    @contextmanager
    def install(self, arm):
        """Swap only the targeted weights. Restore original objects even on a failed forward."""
        if arm not in ARMS:
            raise ValueError(arm)
        with ExitStack() as restore:
            if arm == "d_unmerged" and self.backend == "mlx":
                for key, (mixer, name, layer) in self.targets.items():
                    restore.callback(setattr, mixer, name, layer)
                    setattr(mixer, name, _MLXLoRA(layer, *self.lora[key]))
            if arm == "d_merged":
                for key, (_, _, layer) in self.targets.items():
                    a, b, scale = self.lora[key]
                    original = layer.weight
                    restore.callback(setattr, layer, "weight", original)
                    if self.backend == "torch":
                        merged = (original.float() + (b @ a) * scale).to(original.dtype)
                        layer.weight = self.lib.nn.Parameter(merged, requires_grad=False)
                    else:
                        merged = (original.astype(self.lib.float32) + (b @ a) * scale).astype(original.dtype)
                        self.lib.eval(merged)
                        layer.weight = merged
            self.sync()
            yield

    def cache(self, arm):
        if self.backend == "torch":
            return self.model.make_cache(s0=self.states if arm == "s0" else None)
        return make_mlx_cache(self.model, self.states if arm == "s0" else None)

    def step(self, tokens, cache, arm):
        if self.backend == "torch":
            lora = self.lora if arm == "d_unmerged" else None
            return self.model(tokens, cache=cache, lora=lora)[:, -1, :]
        result = self.model(tokens, cache=cache)[:, -1, :]
        self.lib.eval(result, [entry.state for entry in cache])
        return result

    def logits_cpu(self, logits):
        if self.backend == "torch":
            return logits.float().cpu().numpy().copy()
        import numpy as np
        return np.asarray(logits.astype(self.lib.float32)).copy()


def _trial(runner, arm, prompt, decode):
    runner.sync()
    start = time.perf_counter_ns()
    cache = runner.cache(arm)
    for chunk in prompt:
        first = runner.step(chunk, cache, arm)
    runner.sync()
    prefilled = time.perf_counter_ns()
    for token in decode:
        last = runner.step(token, cache, arm)
    runner.sync()
    done = time.perf_counter_ns()
    return {
        "ttft_ms": (prefilled - start) / 1e6,
        "tpot_ms": (done - prefilled) / (len(decode) * 1e6),
    }, (first, last)


def _parity(unmerged, merged, dtype):
    """Check both endpoints of the matched token stream, allowing for weight rounding."""
    import numpy as np

    bound = 1e-4 if "float32" in str(dtype) else 0.05
    result = {"relative_l2_limit": bound}
    for phase, reference, candidate in zip(("prefill", "decode"), unmerged, merged, strict=True):
        diff = reference - candidate
        error = float(np.linalg.norm(diff) / max(1e-12, float(np.linalg.norm(reference))))
        if not math.isfinite(error) or error > bound:
            raise ValueError(f"Merged LoRA {phase} relative L2 error {error} exceeds {bound}")
        result[phase] = {"relative_l2": error, "max_abs": float(np.abs(diff).max()),
                         "argmax_equal": bool(reference.argmax() == candidate.argmax())}
    return result


def benchmark(runner, *, prompt_tokens, decode_tokens, passes, warmups, repeats, seed):
    """Warm up all arms per length, then interleave trials in seeded random order."""
    if (not prompt_tokens or min(prompt_tokens) < 1 or decode_tokens < 1
            or warmups < 1 or repeats < 1 or passes < 1):
        raise ValueError("Lengths, passes, warmups and repeats must be positive")
    order = random.Random(seed)
    rng = random.Random(seed)
    # Hold the prefix fixed across lengths, and the continuation fixed across all trials.
    prefix = [rng.randrange(runner.cfg.vocab_size) for _ in range(max(prompt_tokens))]
    continuation = [rng.randrange(runner.cfg.vocab_size) for _ in range(decode_tokens)]
    decode = [runner.array([[token]]) for token in continuation]
    report = {
        "backend": runner.backend, "device": str(runner.device), "dtype": str(runner.dtype),
        "backend_version": getattr(runner.lib, "__version__", None),
        "lora_targets": len(runner.lora), "s0_sites": len(runner.states),
        "seed": seed, "passes": passes, "batch_size": 1, "decode_tokens": decode_tokens,
        "warmups": warmups, "repeats": repeats, "prefill_chunk_size": 512,
        "method": "TTFT includes cache creation through prefill logits. TPOT measures cached "
                  "forced-token forward passes. No sampling, tokenization or adapter setup.",
        "measurements": [],
    }
    torch_mode = runner.backend == "torch"
    if torch_mode and runner.device.type == "cuda":
        report["gpu"] = runner.lib.cuda.get_device_name(runner.device)
    previous_loops = runner.model.n_loops if torch_mode else runner.cfg.n_recurrent_loops
    with ExitStack() as stack:
        if torch_mode:
            stack.enter_context(runner.lib.inference_mode())
        stack.callback(runner.model.set_loops, previous_loops)
        runner.model.set_loops(passes)
        for length in prompt_tokens:
            prompt = [runner.array([prefix[i:min(i + 512, length)]]) for i in range(0, length, 512)]
            if not torch_mode:
                runner.lib.eval(prompt, decode)
            samples = {arm: [] for arm in ARMS}
            check = {}
            for trial in range(-warmups, repeats):
                for position, arm in enumerate(order.sample(ARMS, len(ARMS))):
                    with runner.install(arm):
                        sample, logits = _trial(runner, arm, prompt, decode)
                        if trial == -1 and arm in ("d_merged", "d_unmerged"):
                            check[arm] = tuple(runner.logits_cpu(t) for t in logits)
                        del logits
                    if trial >= 0:
                        samples[arm].append({"position": position, **sample})
                if trial == -1:
                    parity = _parity(check["d_unmerged"], check["d_merged"], runner.dtype)
            arms = {}
            for arm, values in samples.items():
                arms[arm] = {
                    metric: summarize([row[metric] for row in values])
                    for metric in ("ttft_ms", "tpot_ms")
                }
                arms[arm]["trials"] = values
            report["measurements"].append({"prompt_tokens": length, "merge_check": parity, "arms": arms})
    return report


def _load(args):
    if args.tiny:
        import numpy as np
        from blood_bench.dory_torch import DoryTorchModel

        model = DoryTorchModel.tiny(seed=args.seed)
        rng = np.random.default_rng(args.seed)
        states = {f"p{i}": rng.normal(0, 0.02, (4, 4, 4)).astype("float32") for i in DORY_GDP_SITES}
        a = rng.normal(0, 0.02, (2, 16)).astype("float32")
        b = rng.normal(0, 0.02, (64, 2)).astype("float32")
        return DoryRunner("torch", model, states, {"layers.15.mixer.up_proj": (a, b, 2.0)})

    if not args.model_dir.is_dir():
        raise FileNotFoundError(args.model_dir)
    states, lora = load_adapters(args.s0, args.lora)
    if args.backend == "torch":
        import torch
        from blood_bench.dory_torch import DoryTorchModel

        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = DoryTorchModel.from_folder(args.model_dir, device=device, dtype=dtype)
    else:
        from blood_bench.dory_server import MLXDoryBackend
        model = MLXDoryBackend(args.model_dir).model
        model.eval()
    return DoryRunner(args.backend, model, states, lora)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["torch", "mlx"], default="torch")
    parser.add_argument("--device", help="Torch device (auto CUDA or CPU)")
    parser.add_argument("--tiny", action="store_true", help="Use synthetic CPU weights, adapters and short defaults")
    parser.add_argument("--model-dir", type=Path, help="Trusted local dense Dory checkpoint")
    parser.add_argument("--s0", type=Path, help="S0 or composite safetensors")
    parser.add_argument("--lora", type=Path, help="LoRA or composite safetensors")
    parser.add_argument("--prompt-tokens", "--prompt-lengths", type=int, nargs="+")
    parser.add_argument("--decode-tokens", type=int)
    parser.add_argument("--passes", type=int)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--out", type=Path, help="Write JSON including raw trials and quartiles")
    args = parser.parse_args(argv)
    if args.tiny and (args.backend != "torch" or args.device not in (None, "cpu")
                      or args.model_dir or args.s0 or args.lora):
        parser.error("--tiny uses CPU Torch synthetic weights and accepts no checkpoints")
    if not args.tiny and not (args.model_dir and args.s0 and args.lora):
        parser.error("Supply --model-dir, --s0 and --lora or use --tiny")
    if args.backend == "mlx" and args.device:
        parser.error("--device applies to Torch only")
    if args.out and (args.out.suffix != ".json"
                     or args.model_dir and args.out.resolve().is_relative_to(args.model_dir.resolve())
                     or any(path and args.out.resolve() == path.resolve() for path in (args.s0, args.lora))):
        parser.error("--out must be a JSON report path outside the model directory")
    runner = _load(args)
    with ExitStack() as stack:
        if args.tiny:
            # Thread pool dispatch dominates the tiny fixture's 16-wide projections.
            stack.callback(runner.lib.set_num_threads, runner.lib.get_num_threads())
            runner.lib.set_num_threads(1)
        started = utc_now_iso()
        report = benchmark(
            runner, prompt_tokens=args.prompt_tokens or ([4, 8] if args.tiny else [512, 2048, 4096]),
            decode_tokens=args.decode_tokens if args.decode_tokens is not None else (3 if args.tiny else 256),
            passes=args.passes if args.passes is not None else (1 if args.tiny else 4),
            warmups=args.warmups, repeats=args.repeats, seed=args.seed,
        )
        if args.tiny:
            report["torch_cpu_threads"] = runner.lib.get_num_threads()
    report.update({"started_utc": started, "platform": platform_info(), "tiny_fixture": args.tiny,
                   "model": args.model_dir.name if args.model_dir else "synthetic CPU fixture",
                   "adapter_sha256": {k: hashlib.sha256(path.read_bytes()).hexdigest()
                                      for k, path in (("s0", args.s0), ("lora", args.lora)) if path}})
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
