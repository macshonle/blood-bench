"""S0 survival and teacher-forced retention on the public CPU fixture."""

import hashlib
import json
import math
import statistics
import struct
from itertools import product
from types import SimpleNamespace

import pytest

from blood_bench.catalog import get_tasks, heldout_family_ids
from blood_bench.dory_server import DORY_GDP_SITES, render_dory_chat
from blood_bench.runner import build_messages
from blood_bench.schema import ContextMode, Split
from scripts import measure_s0_decay as decay


def test_probe_is_train_only():
    task = decay.train_probe()
    assert task.split is Split.TRAIN and task in get_tasks(Split.TRAIN)
    assert task.reference_solution.strip()
    assert task.id not in {t.id for split in (Split.EVAL, Split.CONFIRM) for t in get_tasks(split)}
    assert task.family_id not in heldout_family_ids()


@pytest.mark.parametrize("mode", ["no_anchor", "tiny_anchor"])
def test_exact_archive_span_inside_user_turn(mode):
    def encode(text):
        return list(text.encode("ascii"))

    task = decay.train_probe()
    messages = build_messages(task, ContextMode(mode))
    chat = render_dory_chat(messages)
    start = chat.index(messages[1]["content"])
    for distance in (0, 7, 257, 4096):
        prompt = decay.prompt_ids(encode, task, mode, distance)
        assert len(prompt) == len(chat) + distance
        assert prompt[:start] == encode(chat[:start])
        assert prompt[start + distance:] == encode(chat[start:])
        assert b"blood" not in bytes(prompt[start:start + distance]).lower()


def test_real_defaults_and_guards(tmp_path, monkeypatch):
    def capture(args):
        assert args.passes == 4 and args.prefill_chunk_size == 512 and args.seed == 421
        assert args.distances == [0, 256, 512, 1024, 2048, 4096]
        assert args.modes == ["no_anchor", "tiny_anchor"]
        return {"measurements": []}

    monkeypatch.setattr(decay, "measure", capture)
    args = ["--backend", "mlx", "--model-dir", str(tmp_path), "--s0", "a.safetensors"]
    decay.main(args)
    for extra in (["--device", "cpu"], ["--out", str(tmp_path / "config.json")],
                  ["--s0", "a=other.safetensors"], ["--distances", "-1"], ["--prefill-chunk-size", "0"]):
        with pytest.raises(SystemExit):
            decay.main(args + extra)


def test_tiny_two_adapters_and_zero_identity(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from blood_bench.dory_train import save_safetensors_f32

    rng = torch.Generator().manual_seed(421)
    sites = [f"p{i}" for i in DORY_GDP_SITES]
    states = {k: torch.randn(4, 4, 4, generator=rng) * 0.02 for k in sites}
    zeros = {k: torch.zeros_like(v) for k, v in states.items()}
    bundle = {f"s0.{k}": -v for k, v in states.items()}
    bundle.update({f"s_offset.{k}": v for k, v in zeros.items()})
    paths = {"blood": tmp_path / "blood.safetensors", "snapshot": tmp_path / "combined.safetensors",
             "zero": tmp_path / "zero.safetensors"}
    meta = {"family": "dory2", "adapter_kind": "s0"}
    save_safetensors_f32(paths["blood"], states, meta)
    save_safetensors_f32(paths["snapshot"], bundle, dict(meta, adapter_kind="bundle"))
    save_safetensors_f32(paths["zero"], zeros, meta)

    out = tmp_path / "report.json"
    decay.main(["--tiny", "--distances", "0", "7", "--out", str(out),
                "--s0", str(paths["blood"]), "--s0", f"snapshot={paths['snapshot']}",
                "--s0", str(paths["zero"])])
    table = capsys.readouterr().out
    report = json.loads(out.read_text())
    assert report["started_utc"] and report["platform"] and report["model"] and report["dtype"]
    assert report["backend"] == "torch" and report["device"] == "cpu"
    assert report["passes"] == 1 and report["state_loop_index"] == 0
    assert report["train_probe_task_id"] == decay.train_probe().id and report["target_token_count"] > 0
    assert report["adapter_sha256"] == {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    assert "nll_gain" in table and all(name in table for name in paths)

    modes = ("no_anchor", "tiny_anchor")
    counts = report["prompt_token_counts"]
    for mode in modes:
        assert counts[mode]["7"] == counts[mode]["0"] + 7
    assert counts["tiny_anchor"]["0"] > counts["no_anchor"]["0"] > 0
    rows = report["measurements"]
    assert len(rows) == 12
    assert {(r["adapter"], r["mode"], r["distance"]) for r in rows} == set(product(paths, modes, [0, 7]))
    for row in rows:
        assert row["prompt_token_count"] == counts[row["mode"]][str(row["distance"])]
        assert set(row["per_site"]) == set(sites)
        norms = [s["rel_state_l2"] for s in row["per_site"].values()]
        assert all(math.isfinite(x) and x >= 0 for x in norms)
        assert all(abs(s["state_cos_vs_s0"]) <= 1.000001 for s in row["per_site"].values())
        for fn in (statistics.mean, statistics.median, min, max):
            assert row[f"{fn.__name__}_rel_state_l2"] == pytest.approx(fn(norms))
        deltas = [row["mean_kl_s0_vs_frozen"], row["mean_js_divergence"], row["mean_logit_l2"],
                  row["argmax_flip_rate"], row["nll_gain"]]
        assert all(math.isfinite(x) for x in [*deltas, row["nll_frozen"], row["nll_s0"]])
        assert 0 <= row["argmax_flip_rate"] <= 1
        assert row["nll_gain"] == pytest.approx(row["nll_frozen"] - row["nll_s0"], abs=1e-6)
        if row["adapter"] == "zero":
            assert all(x == 0.0 for x in [*norms, *deltas])
        else:
            assert row["mean_rel_state_l2"] > 0 and row["mean_logit_l2"] > 0


def test_s0_checkpoint_rejections(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from blood_bench.dory_train import save_safetensors_f32

    path = tmp_path / "invalid.safetensors"
    shape = (4, 4, 4)
    states = {f"p{i}": torch.ones(shape) for i in DORY_GDP_SITES}
    meta = {"family": "dory2", "adapter_kind": "s0"}
    for tensors, metadata in [
        (states, dict(meta, adapter_kind="s_offset")),
        (states, dict(meta, adapter_kind="bundle")),  # unprefixed sites are ambiguous
        ({f"s_offset.{k}": v for k, v in states.items()}, dict(meta, adapter_kind="bundle")),
        (states, {"adapter_kind": "s0"}),
        (states, {"family": "dory2"}),
        (states, dict(meta, family="other")),
        (dict(states, p15=torch.ones(4, 2, 8)), meta),
        ({k: v for k, v in states.items() if k != "p15"}, meta),
        (dict(states, p16=states["p15"]), meta),
    ]:
        save_safetensors_f32(path, tensors, metadata)
        with pytest.raises(ValueError):
            decay.load_s0(path, shape)

    save_safetensors_f32(path, states, meta)
    # The writer now rejects non-finite weights. Simulate corruption after a valid write.
    valid = path.read_bytes()
    path.write_bytes(valid[:-4] + struct.pack("<f", float("nan")))
    with pytest.raises(ValueError, match="Non-finite S0 tensor"):
        decay.load_s0(path, shape)

    path.write_bytes(valid.replace(b'"F32"', b'"I32"', 1))
    with pytest.raises(ValueError):
        decay.load_s0(path, shape)


def test_state_and_output_metrics_against_known_distributions():
    np = pytest.importorskip("numpy")
    s0 = {k: np.array([3, 4], dtype=np.float32) for k in decay.SITES}
    frozen = {k: np.ones_like(v) for k, v in s0.items()}
    seeded = {k: frozen[k] - 2 * v for k, v in s0.items()}
    states = decay.state_metrics(frozen, seeded, s0)
    assert states["mean_rel_state_l2"] == 2
    assert states["per_site"]["p15"]["state_cos_vs_s0"] == -1

    # Only the first prediction changes, from (1/2, 1/2) to (1/4, 3/4).
    a = math.log(3)
    base = np.array([[0, 0], [a, 0]], dtype=np.float32)
    logits = np.array([[0, a], [a, 0]], dtype=np.float32)
    scores = decay.output_metrics(base, logits, [1, 0])
    kl = 0.25 * math.log(0.5) + 0.75 * math.log(1.5)
    js = (0.25 * math.log(2/3) + 0.75 * math.log(6/5) + 0.5 * math.log(4/3) + 0.5 * math.log(4/5)) / 2
    assert scores == pytest.approx({
        "mean_kl_s0_vs_frozen": kl / 2, "mean_js_divergence": js / 2,
        "mean_logit_l2": a / 2, "argmax_flip_rate": 0.5,
        "nll_frozen": -math.log(0.5 * 0.75) / 2, "nll_s0": -math.log(0.75),
        "nll_gain": math.log(1.5) / 2,
    })


def test_cached_teacher_forcing_matches_full_forward_and_prompt_only_states():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from blood_bench.dory_torch import DoryTorchModel

    model = DoryTorchModel.tiny(seed=421)
    probe = decay.DoryProbe(model, "torch", passes=2, chunk_size=3)
    prompt, target = [9, 8, 7, 6, 5], [1, 2, 3, 4, 5]
    s0 = {k: np.full((4, 4, 4), 0.02, dtype=np.float32) for k in decay.SITES}
    seed = {k: torch.from_numpy(v) for k, v in s0.items()}
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.inference_mode():
            states, logits = probe.run(prompt, target, s0)
            full = model(torch.tensor([prompt + target]), s0=seed)
            np.testing.assert_allclose(logits, full[0, len(prompt) - 1:-1].numpy(), atol=1e-4, rtol=1e-4)
            # Replay just the prompt at the same chunk boundaries for bitwise state parity.
            cache = model.make_cache(s0=seed)
            for chunk in torch.tensor([prompt]).split(3, dim=1):
                model(chunk, cache=cache)
            for site in DORY_GDP_SITES:
                np.testing.assert_array_equal(states[f"p{site}"], cache.slots[site, 1].state[0].numpy())
    finally:
        torch.set_num_threads(previous)


def test_mlx_final_loop_snapshot_survives_cache_updates_and_cleanup():
    np = pytest.importorskip("numpy")
    # Compact, permuted cache with a reserved KV slot. Simulate in-place writes
    # during teacher forcing so a view of the prompt state would fail this test.
    keys = [(site - 1, loop) for site in DORY_GDP_SITES for loop in (0, 1)]
    plan = {key: i + 1 for i, key in enumerate(reversed(keys))}
    clears = []

    class Entry(list):
        @property
        def state(self):
            return self

    class Model:
        args = SimpleNamespace(n_recurrent_loops=2, layer_types=["linear_attention"] * max(DORY_GDP_SITES))

        def _cache_plan(self):
            return plan, len(plan) + 1

        def make_cache(self):
            return [Entry([None, None]) for _ in range(len(plan) + 1)]

        def __call__(self, tokens, cache):
            for (_, loop), slot in plan.items():
                cache[slot][1] = cache[slot][1].copy() if cache[slot][0] is None else cache[slot][1]
                cache[slot][0] = True
                cache[slot][1] += tokens.size * (loop + 1)
            return tokens[:, :, None]

    probe = object.__new__(decay.DoryProbe)
    probe.model, probe.backend, probe.plan, probe.loop, probe.chunk_size = Model(), "mlx", plan, 1, 2
    probe.lib = SimpleNamespace(array=np.array, float32=np.float32, eval=lambda *args: None,
                                clear_cache=lambda: clears.append(True))
    seed = {f"p{i}": np.full((1, 1, 1), i, dtype=np.float32) for i in DORY_GDP_SITES}
    states, logits = probe.run([3, 4, 5], [6, 7, 8], seed)
    assert clears == [True]
    assert logits[:, 0].tolist() == [5, 6, 7]
    for i in DORY_GDP_SITES:
        assert states[f"p{i}"].item() == i + 6
