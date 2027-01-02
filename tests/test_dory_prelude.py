"""Exact student prelude reuse and gradient boundaries on tiny CPU Dory."""

import json
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from blood_bench import dory_train
from blood_bench.dory_server import load_safetensors_with_meta
from blood_bench.dory_torch import DORY_GDP_SITES, DoryTorchModel, _Attention, iter_lora_targets


def _repeated_kv(layer, q, k, v, **kwargs):
    return F.scaled_dot_product_attention(
        q, k.repeat_interleave(layer.groups, 1), v.repeat_interleave(layer.groups, 1), **kwargs,
    )


@pytest.mark.parametrize("arm,scope,placement,stop", [
    ("s0", "all", "disjoint", 14),
    ("d", "recurrent_bridge", "disjoint", 12),
    ("s0+d", "recurrent_bridge", "disjoint", 12),
    ("d", "recurrent", "disjoint", 14),
    ("d", "all", "disjoint", 1),
    ("d", "all", "all", 0),
])
def test_student_prelude_logits_loss_and_gradients(arm, scope, placement, stop):
    model = DoryTorchModel.tiny(seed=13).requires_grad_(False)
    gen = torch.Generator().manual_seed(42)
    params = []

    def param(*shape):
        p = torch.nn.Parameter(torch.randn(shape, generator=gen) * 0.1)
        params.append(p)
        return p

    s0 = {f"p{i}": param(4, 4, 4) for i in DORY_GDP_SITES} if "s0" in arm else None
    lora = None
    if "d" in arm:
        # Nonzero B exercises gradients for both factors on the first backward.
        lora = {k: (param(2, fin), param(fout, 2), 2.0)
                for k, fin, fout in iter_lora_targets(model.cfg, scope=scope, placement=placement)}
    assert model.frozen_prefix_layers(lora) == stop
    ids = torch.tensor([[1, 9, 3, 4, 2, 7]])

    def run(**options):
        logits = model(ids, passes=2, s0=s0, lora=lora, logits_start=2, **options)
        loss = F.cross_entropy(logits[0, :-1], ids[0, 3:])
        return logits.detach(), loss.detach(), *torch.autograd.grad(loss, params)

    def compare(actual, reference):
        for value, expected in zip(actual, reference, strict=True):
            torch.testing.assert_close(value, expected, rtol=0, atol=1e-6)

    # The unoptimized reference visits all layers with ordinary autograd.
    with patch.object(model, "frozen_prefix_layers", return_value=0):
        reference = run()
    visits = []
    with model.layers[0].register_forward_pre_hook(lambda *_: visits.append(torch.is_grad_enabled())):
        with patch.object(torch.utils.checkpoint, "checkpoint", wraps=torch.utils.checkpoint.checkpoint) as ckpt:
            bypassed = run(grad_checkpoint=True)
        assert ckpt.call_count == len(model.layers) + model.cfg.n_recurrent_layers - stop
        assert all(call.kwargs["preserve_rng_state"] is False for call in ckpt.call_args_list)
    assert visits and (visits == [False] if stop else all(visits))
    compare(bypassed, reference)
    with torch.inference_mode():
        hidden = model.encode_prelude(ids, stop)
    with patch.object(model.embed_tokens, "forward", side_effect=AssertionError("embedding recomputed")):
        cached_args = dict(grad_checkpoint=True, prelude_hidden=hidden, prelude_layer_count=stop)
        compare(run(**cached_args), reference)

    # Explicit KV expansion and GQA can dispatch to different CPU kernels.
    # Hold the backend fixed to isolate the combined changes across all 52 layers.
    with sdpa_kernel(SDPBackend.MATH):
        with patch.object(model, "frozen_prefix_layers", return_value=0), patch.object(_Attention, "_sdpa", _repeated_kv):
            repeated = run()
        with torch.inference_mode():
            cached_args["prelude_hidden"] = model.encode_prelude(ids, stop)
        compare(run(**cached_args), repeated)


def test_prelude_rejects_invalid_or_unsafe_skips():
    model = DoryTorchModel.tiny().requires_grad_(False)
    ids = torch.tensor([[1, 2, 3]])
    for n in (-1, 15):
        with pytest.raises(ValueError, match="num_layers"):
            model.encode_prelude(ids, n)
        with pytest.raises(ValueError, match="prelude_layer_count"):
            model(ids, prelude_layer_count=n)
    with pytest.raises(ValueError, match="requires prelude_hidden"):
        model(ids, prelude_layer_count=1)
    h = model.encode_prelude(ids, 2)
    with pytest.raises(ValueError, match="shape"):
        model(ids, prelude_hidden=h[:, :-1], prelude_layer_count=2)
    with pytest.raises(ValueError, match="dtype"):
        model(ids, prelude_hidden=h.double(), prelude_layer_count=2)
    with pytest.raises(ValueError, match="incremental cache"):
        model(ids, prelude_hidden=h, prelude_layer_count=2, cache=model.make_cache())
    with torch.no_grad(), pytest.raises(ValueError, match="skip"):
        model(ids, prelude_hidden=h, prelude_layer_count=2,
              lora={"layers.1.mixer.up_proj": (torch.zeros(1, 16), torch.zeros(64, 1), 1.)})
    model.layers[1].requires_grad_(True)
    assert model.frozen_prefix_layers() == 1
    with pytest.raises(ValueError, match="skip"):
        model(ids, prelude_hidden=h, prelude_layer_count=2)
    model.embed_tokens.requires_grad_(True)
    assert model.frozen_prefix_layers() == 0


def test_prelude_budget_checks_all_tokens_before_encoding(monkeypatch):
    model = DoryTorchModel.tiny().requires_grad_(False)
    examples = [([1, 2, 3], [4]), ([8, 9], [5, 6, 7])]
    size = 9 * 16 * 4
    monkeypatch.setattr(dory_train, "_PRELUDE_CACHE_LIMIT_BYTES", size - 1)
    with patch.object(model, "encode_prelude", side_effect=AssertionError("over budget")):
        assert dory_train._precompute_student_prelude(model, examples, 14) is None
    monkeypatch.setattr(dory_train, "_PRELUDE_CACHE_LIMIT_BYTES", size)
    cache = dory_train._precompute_student_prelude(model, examples, 14)
    assert [h.shape for h in cache] == [(1, 4, 16), (1, 5, 16)]
    assert all(h.device.type == "cpu" and not h.is_inference() and not h.requires_grad for h in cache)
    assert sum(h.nbytes for h in cache) == size


def test_trainer_reuses_correct_rows_across_epochs_and_bypasses_layer_zero(tmp_path, monkeypatch):
    class Tokenizer:
        def encode(self, text):
            return [1, 2, 3] if "one" in text else [5, 6, 7, 8]

    pack = tmp_path / "train.jsonl"
    pack.write_text("".join(json.dumps({
        "split": "train", "id": name, "student_messages": [{"role": "user", "content": name}],
        "target_completion": name,
    }) + "\n" for name in ("one", "two")))
    model = DoryTorchModel.tiny(seed=19)
    precomputed = []
    encode = model.encode_prelude

    def observe(ids, n):
        assert torch.is_inference_mode_enabled()
        precomputed.append((ids.shape[1], n))
        return encode(ids, n)

    monkeypatch.setattr(model, "encode_prelude", observe)

    def train(name, scope="recurrent_bridge", placement="disjoint"):
        out = tmp_path / (name + ".safetensors")
        cfg = dory_train.DoryTrainConfig(
            arm="s0+d", out_path=out, distill_path=pack, loss="ce", passes=1,
            epochs=2, grad_accum=1, lora_rank=2, lora_scope=scope, lora_placement=placement,
        )
        meta = dory_train.train_dory_adapter(model, Tokenizer(), cfg)
        return meta, load_safetensors_with_meta(out)[0]

    cached, weights = train("cached")
    assert precomputed == [(6, 12), (8, 12)]
    assert cached["prelude_cache_bytes"] == (6 + 8) * 16 * 4
    precomputed.clear()
    overlapping, _ = train("all", scope="all", placement="all")
    assert overlapping["frozen_prefix_layers"] == overlapping["prelude_cache_bytes"] == 0
    assert not precomputed
    monkeypatch.setattr(dory_train, "_PRELUDE_CACHE_LIMIT_BYTES", 0)
    fallback, baseline = train("fallback")
    assert not precomputed
    assert fallback["prelude_cache_bytes"] == 0
    assert fallback["frozen_prefix_layers"] == cached["frozen_prefix_layers"] == 12
    assert weights == baseline
