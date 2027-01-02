"""Shared teacher-prefix caching, cloning, and HF training invariants for Nemotron."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from blood_bench.nemotron_hooks import TinyNemotronMamba2Model, discover_mamba2_sites
from blood_bench.nemotron_state import forward_logits
from blood_bench.nemotron_train import (
    NemotronTrainConfig,
    _clone_nemotron_cache,
    _make_nemotron_teacher_cache,
    _precompute_nemotron_teacher_topk,
    capture_nemotron_s0_snapshot,
    train_nemotron_adapter,
)


def _native_hf():
    pytest.importorskip("transformers.models.nemotron_h")
    from transformers import NemotronHConfig, NemotronHForCausalLM

    config = NemotronHConfig(
        vocab_size=128,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=8,
        ssm_state_size=12,
        n_groups=2,
        conv_kernel=4,
        chunk_size=4,
        attn_implementation="eager",
        layers_block_type=["linear_attention", "full_attention", "linear_attention"],
        hybrid_override_pattern="M*M",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return NemotronHForCausalLM(config).float().eval().requires_grad_(False)


def _collect_tensor_ptrs(obj) -> set[int]:
    ptrs: set[int] = set()
    seen: set[int] = set()

    def walk(x):
        if x is None or isinstance(x, (bool, int, float, str, bytes)):
            return
        if isinstance(x, torch.Tensor):
            ptrs.add(x.data_ptr())
            return
        oid = id(x)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(x, (list, tuple)):
            for item in x:
                walk(item)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        else:
            if hasattr(x, "__dict__"):
                for v in vars(x).values():
                    walk(v)
            for cls in type(x).__mro__:
                slots = getattr(cls, "__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for s in slots:
                    if s not in ("__dict__", "__weakref__") and hasattr(x, s):
                        walk(getattr(x, s))

    walk(obj)
    return ptrs


def test_tiny_nemotron_teacher_prefills_once_and_matches_independent():
    model = TinyNemotronMamba2Model.create(seed=421)
    prefix = list(range(73))
    examples = [
        (prefix + [84, 85], [1]),
        (prefix + [91, 92, 93], list(range(36))),
        (prefix + [97], [10, 11, 12]),
    ]
    settings = dict(top_k=8, chunk_size=32)
    calls: dict[object, list[list[int]]] = {}

    def record(_model, args, kwargs):
        ids = args[0] if args else kwargs["input_ids"]
        calls.setdefault(kwargs["cache"], []).append(ids[0].tolist())

    with model.register_forward_pre_hook(record, with_kwargs=True):
        cached = _precompute_nemotron_teacher_topk(model, examples, **settings)

    base, *branches = calls.values()
    assert base == [prefix[:32], prefix[32:64]]
    for (prompt, target), chunks in zip(examples, branches, strict=True):
        assert [tok for chunk in chunks for tok in chunk] == prompt[64:] + target[:-1]

    for example, (ids, values) in zip(examples, cached, strict=True):
        (ref_ids, ref_values), = _precompute_nemotron_teacher_topk(model, [example], **settings)
        assert ids.shape == values.shape == (len(example[1]), 8)
        assert ids.dtype == torch.int32 and values.dtype == torch.bfloat16
        assert torch.equal(ids, ref_ids)
        assert torch.equal(values, ref_values)


def test_tiny_nemotron_interleaved_headers_prefill_once_each():
    model = TinyNemotronMamba2Model.create(seed=421)
    direct = list(range(100))
    edit = list(range(64)) + list(reversed(range(64, 108)))
    examples = [
        (direct + [83, 84], [7]),
        (edit + [91, 92], [2, 3, 4]),
        (direct[:96], [5, 6]),
        (edit + [95, 96], [11, 12]),
        (direct + [88, 89], [8, 9, 10]),
        ([11, 12], [13]),
    ]
    settings = dict(top_k=8, chunk_size=96)
    calls: dict[object, list[int]] = {}

    def record(_model, args, kwargs):
        ids = args[0] if args else kwargs["input_ids"]
        calls.setdefault(kwargs["cache"], []).extend(ids[0].tolist())

    with model.register_forward_pre_hook(record, with_kwargs=True):
        grouped = _precompute_nemotron_teacher_topk(model, examples, **settings)

    assert list(calls.values()).count(direct[:96]) == 1
    assert list(calls.values()).count(edit[:96]) == 1
    assert len(calls) == len(examples) + 2
    for example, (ids, values) in zip(examples, grouped, strict=True):
        (ref_ids, ref_values), = _precompute_nemotron_teacher_topk(model, [example], **settings)
        assert torch.equal(ids, ref_ids)
        assert torch.equal(values, ref_values)


def test_native_hf_nemotron_shared_prefix_matches_independent():
    model = _native_hf()
    if _make_nemotron_teacher_cache(model) is None:
        pytest.skip("Installed Transformers does not expose NemotronH recurrent DynamicCache")

    prefix = [i % 120 + 1 for i in range(73)]
    examples = [
        (prefix + [14, 15], [1]),
        (prefix + [21, 22, 23], [4, 5, 6, 7, 8]),
        (prefix + [27], [10, 11, 12]),
    ]
    settings = dict(top_k=8, chunk_size=32)
    seen_caches: list[object] = []
    projected_lengths: list[int] = []

    def record_forward(_model, _args, kwargs):
        c = kwargs.get("past_key_values") or kwargs.get("cache") or kwargs.get("cache_params")
        if c is not None:
            seen_caches.append(c)

    def record_lm_head(_mod, args):
        projected_lengths.append(int(args[0].shape[1]))

    with (
        model.register_forward_pre_hook(record_forward, with_kwargs=True),
        model.lm_head.register_forward_pre_hook(record_lm_head),
    ):
        cached = _precompute_nemotron_teacher_topk(model, examples, **settings)

    # 1 base cache + 3 cloned branch caches = 4 distinct cache objects.
    assert len(set(seen_caches)) == 4
    # First two chunks are the shared 64-token prefix; each must project only 1 token.
    assert projected_lengths[:2] == [1, 1]

    for example, (ids, values) in zip(examples, cached, strict=True):
        with torch.inference_mode():
            full = forward_logits(
                model,
                torch.tensor([example[0] + example[1][:-1]], dtype=torch.long),
                logits_to_keep=len(example[1]),
            )[0]
            ref = full.float().topk(8, dim=-1)
        assert ids.shape == values.shape == (len(example[1]), 8)
        assert ids.dtype == torch.int32 and values.dtype == torch.bfloat16
        assert torch.equal(ids, ref.indices.int())
        torch.testing.assert_close(values.float(), ref.values.bfloat16().float(), atol=1e-2, rtol=1e-2)


def test_nemotron_cache_clone_owns_all_tensors_including_slots_and_hf():
    model = TinyNemotronMamba2Model.create(seed=1)
    with torch.inference_mode():
        base = model.make_cache()
        model(torch.tensor([[1, 2, 3, 4, 5]]), cache=base)
        branch = _clone_nemotron_cache(base, model.device, pin_memory=False)
        assert branch is not base
        assert _collect_tensor_ptrs(base).isdisjoint(_collect_tensor_ptrs(branch))

    class SlottedLayer:
        __slots__ = ("state", "nested")

        def __init__(self, state: torch.Tensor, nested: list[torch.Tensor]) -> None:
            self.state = state
            self.nested = nested

    orig_slotted = SlottedLayer(torch.ones(2, 2), [torch.zeros(3)])
    dup_slotted = _clone_nemotron_cache(orig_slotted, torch.device("cpu"))
    assert dup_slotted is not orig_slotted
    assert _collect_tensor_ptrs(orig_slotted).isdisjoint(_collect_tensor_ptrs(dup_slotted))

    hf_model = _native_hf()
    hf_cache = _make_nemotron_teacher_cache(hf_model)
    if hf_cache is not None:
        with torch.inference_mode():
            forward_logits(hf_model, torch.tensor([[1, 2, 3, 4, 5]]), cache=hf_cache, logits_to_keep=1)
        hf_dup = _clone_nemotron_cache(hf_cache, torch.device("cpu"))
        orig_ptrs = _collect_tensor_ptrs(hf_cache)
        dup_ptrs = _collect_tensor_ptrs(hf_dup)
        assert orig_ptrs and orig_ptrs.isdisjoint(dup_ptrs)


def test_native_hf_trainer_uses_grad_checkpoint_and_target_only_logits(tmp_path):
    model = _native_hf()

    class ByteTokenizer:
        def encode(self, text):
            return [byte % 120 + 1 for byte in text.encode()]

    data = tmp_path / "train.jsonl"
    data.write_text(
        json.dumps(
            {
                "id": "one",
                "split": "train",
                "student_messages": [{"role": "user", "content": "hello world"}],
                "target_completion": "xyz",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    projected_lengths: list[int] = []
    mixer_calls: list[int] = []
    sites = discover_mamba2_sites(model)
    handles = [
        model.lm_head.register_forward_pre_hook(lambda _m, args: projected_lengths.append(int(args[0].shape[1]))),
        *[
            model.model.layers[s.layer_idx].mixer.register_forward_pre_hook(
                lambda _m, _a, idx=s.layer_idx: mixer_calls.append(idx)
            )
            for s in sites
        ],
    ]
    try:
        meta = train_nemotron_adapter(
            model,
            ByteTokenizer(),
            NemotronTrainConfig(
                arm="s0",
                out_path=tmp_path / "s0.safetensors",
                distill_path=data,
                loss="ce",
                epochs=1,
                grad_accum=1,
                grad_checkpoint=True,
            ),
        )
    finally:
        for h in handles:
            h.remove()

    assert meta["grad_checkpoint"] is True
    assert not model.training
    # Each Mamba-2 site runs twice per step (forward + checkpoint replay on backward).
    assert all(mixer_calls.count(s.layer_idx) == 2 for s in sites)
    # Target completion "xyz<|im_end|>\n" is 14 bytes; lm_head must project only those 14 tokens.
    assert len(projected_lengths) == 1 and projected_lengths[0] < 20


def test_native_hf_snapshot_chunks_with_logits_to_keep(tmp_path):
    model = _native_hf()
    if _make_nemotron_teacher_cache(model) is None:
        pytest.skip("Installed Transformers does not expose NemotronH recurrent DynamicCache")

    class LongTok:
        def encode(self, _text):
            return [i % 120 + 1 for i in range(40)]

    projected: list[int] = []
    with model.lm_head.register_forward_pre_hook(lambda _m, args: projected.append(int(args[0].shape[1]))):
        meta = capture_nemotron_s0_snapshot(
            model,
            LongTok(),
            skill_text="A guide",
            out_path=tmp_path / "snap.safetensors",
            chunk_size=16,
        )
    assert meta["s0_params"] == sum(s.numel for s in discover_mamba2_sites(model))
    # 40 tokens in chunks of 16 -> 3 chunks, each projecting only 1 token.
    assert projected == [1, 1, 1]
