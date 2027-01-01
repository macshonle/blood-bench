"""Model-only latency measurements on synthetic public fixtures."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import bench_latency as bench


def test_inclusive_quartiles_and_invalid_samples():
    assert bench.summarize([4, 3, 5, 1, 2]) == {"median": 3, "q1": 2, "q3": 4, "iqr": 2}
    assert bench.summarize([2]) == {"median": 2, "q1": 2, "q3": 2, "iqr": 0}
    for bad in ([], [0], [-1], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            bench.summarize(bad)


def test_separate_prefill_and_per_token_clocks(monkeypatch):
    calls = []
    cache = object()

    def step(token, state, arm):
        assert state is cache and arm == "s0"
        calls.append(token)
        return token

    runner = SimpleNamespace(
        sync=lambda: calls.append("sync"),
        cache=lambda arm: calls.append(arm) or cache,
        step=step,
    )
    clock = iter([0, 10_000_000, 18_000_000])
    monkeypatch.setattr(bench.time, "perf_counter_ns", lambda: next(clock))
    metrics, endpoints = bench._trial(runner, "s0", [1, 2], [3, 4, 5, 6])
    assert calls == ["sync", "s0", 1, 2, "sync", 3, 4, 5, 6, "sync"]
    assert endpoints == (2, 6)
    assert metrics == {"ttft_ms": 10.0, "tpot_ms": 2.0}


def test_normal_defaults_and_output_guard(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    settings = {}
    monkeypatch.setattr(bench, "_load", lambda args: None)
    monkeypatch.setattr(bench, "benchmark", lambda runner, **kw: settings.update(kw) or {})
    adapter = tmp_path / "adapter.safetensors"
    adapter.touch()
    args = ["--model-dir", str(checkpoint), "--s0", str(adapter), "--lora", str(adapter)]
    bench.main([*args, "--out", str(tmp_path / "output.json")])
    assert settings["prompt_tokens"] == [512, 2048, 4096]
    assert settings["decode_tokens"] == 256
    assert settings["warmups"] > 0 and settings["repeats"] > 1
    with pytest.raises(SystemExit):
        bench.main([*args, "--out", str(checkpoint / "config.json")])
    assert not (checkpoint / "config.json").exists()


def test_mlx_s0_uses_per_loop_plan_without_touching_other_slots():
    np = pytest.importorskip("numpy")
    runner = object.__new__(bench.DoryRunner)
    runner.backend = "mlx"
    sites = bench.DORY_GDP_SITES
    runner.cfg = SimpleNamespace(n_recurrent_loops=2, layer_types=["linear_attention"] * max(sites))
    # Simulate compressed cache indexing with a reserved leading KV slot.
    keys = [(site - 1, loop) for site in sites for loop in range(2)]
    plan = {key: i + 1 for i, key in enumerate(reversed(keys))}
    count = len(plan) + 1
    runner.model = SimpleNamespace(
        args=runner.cfg,
        make_cache=lambda: [[None, None] for _ in range(count)],
        _cache_plan=lambda: (plan, count),
    )
    runner.states = {f"p{site}": np.full((2, 3, 4), site) for site in sites}
    cache = runner.cache("s0")
    assert cache[0] == [None, None]
    for (idx, _), slot in plan.items():
        assert cache[slot][0] is None
        assert cache[slot][1].shape == (1, 2, 3, 4)
        assert (cache[slot][1] == idx + 1).all()
    assert all(slot == [None, None] for slot in runner.cache("frozen"))
    plan[keys[1]] = plan[keys[0]]
    with pytest.raises(ValueError, match="cache layout"):
        runner.cache("s0")


def test_reject_wrong_merge_at_either_endpoint():
    np = pytest.importorskip("numpy")
    values = np.ones((1, 8))
    for pair in ((values * 2, values), (values, values * 2)):
        with pytest.raises(ValueError, match="relative L2"):
            bench._parity((values, values), pair, "float32")


def test_bundle_reader_checks_metadata_and_factor_pairs(tmp_path):
    torch = pytest.importorskip("torch")
    from blood_bench.dory_train import save_safetensors_f32

    path = tmp_path / "bundle.safetensors"
    meta = {"family": "dory2", "adapter_kind": "bundle", "lora_rank": "2", "lora_alpha": "4"}
    target = "layers.15.mixer.up_proj"
    tensors = {"s0.p15": torch.ones(4, 4, 4), "s_offset.p15": torch.zeros(4, 4, 4),
               f"lora.{target}.lora_A": torch.ones(2, 16), f"lora.{target}.lora_B": torch.ones(64, 2)}
    save_safetensors_f32(path, tensors, meta)
    states, lora = bench.load_adapters(path, path)
    assert list(states) == ["p15"] and states["p15"].sum() == 64
    assert list(lora) == [target] and lora[target][2] == 2.0
    del tensors[f"lora.{target}.lora_B"]
    save_safetensors_f32(path, tensors, meta)
    with pytest.raises(ValueError, match="Incomplete LoRA"):
        bench.load_adapters(path, path)
    save_safetensors_f32(path, tensors, dict(meta, family="different"))
    with pytest.raises(ValueError, match="Dory"):
        bench.load_adapters(path, path)


def test_tiny_cpu_measurement_cache_isolation_and_restore(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    runner = bench._load(SimpleNamespace(tiny=True, seed=421))
    previous_threads = torch.get_num_threads()
    previous_loops = runner.model.n_loops
    layer = runner.model.layers[15].mixer.up_proj
    original = layer.weight
    before = {k: p.clone() for k, p in runner.model.state_dict().items()}
    caches = []
    initial_states = []
    observed = []

    def capture(module, args, kwargs):
        cache = kwargs["cache"]
        if args[0].shape[1] > 1:
            initial_states.append(cache.slots[15, 0].state is not None)
        caches.append(cache)
        observed.append((args[0].tolist(), kwargs["lora"] is not None, layer.weight is not original))

    monkeypatch.setattr(bench, "_load", lambda args: runner)
    output = tmp_path / "smoke.json"
    with runner.model.register_forward_pre_hook(capture, with_kwargs=True):
        bench.main(["--tiny", "--prompt-tokens", "3", "--decode-tokens", "2",
                    "--warmups", "1", "--repeats", "2", "--passes", "1", "--out", str(output)])
    report = json.loads(output.read_text())
    assert report["tiny_fixture"] and report["device"] == "cpu"
    assert report["torch_cpu_threads"] == 1 and torch.get_num_threads() == previous_threads
    measurement, = report["measurements"]
    assert measurement["prompt_tokens"] == 3
    assert set(measurement["arms"]) == {"frozen", "s0", "d_merged", "d_unmerged"}
    for arm in measurement["arms"].values():
        assert len(arm["trials"]) == 2  # the warmup never enters the summary
        for metric in ("ttft_ms", "tpot_ms"):
            assert arm[metric] == bench.summarize([sample[metric] for sample in arm["trials"]])
    for phase in ("prefill", "decode"):
        assert measurement["merge_check"][phase]["relative_l2"] < 1e-4

    assert len(caches) == 4 * 3 * 3
    assert len({id(cache) for cache in caches}) == 4 * 3
    assert sum(initial_states) == 3
    assert sum(unmerged for _, unmerged, _ in observed) == 3 * 3
    assert sum(merged for _, _, merged in observed) == 3 * 3
    tokens = [entry[0] for entry in observed]
    assert [len(x[0]) for x in tokens[:3]] == [3, 1, 1]
    for i in range(0, len(caches), 3):
        assert caches[i] is caches[i + 1] is caches[i + 2]
        assert tokens[i:i + 3] == tokens[:3]

    assert runner.model.n_loops == previous_loops
    assert layer.weight is original
    with pytest.raises(RuntimeError, match="failed trial"), runner.install("d_merged"):
        assert not torch.equal(layer.weight, original)
        raise RuntimeError("failed trial")
    assert layer.weight is original
    for key, tensor in runner.model.state_dict().items():
        assert torch.equal(tensor, before[key])
