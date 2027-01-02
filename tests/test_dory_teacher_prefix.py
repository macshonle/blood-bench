"""Shared teacher prefill on the synthetic Dory fixture."""

import pytest

torch = pytest.importorskip("torch")

from blood_bench.dory_torch import DoryTorchModel
from blood_bench.dory_train import _clone_teacher_cache, _precompute_teacher_topk, _teacher_prefix_length


def test_teacher_prefix_threshold_and_last_prompt_token():
    common = list(range(64))
    assert _teacher_prefix_length([(common, [1]), (common, [2])]) == 0
    assert _teacher_prefix_length([(common + [3], [1]), (common + [3, 4], [2])]) == 64
    assert _teacher_prefix_length([(common + [3], [1]), (common + [4], [2])]) == 64
    assert _teacher_prefix_length([
        (common + [3], [1]), (common + [4], [2]), (common[:-1] + [99, 4], [3]),
    ]) == 0


def test_teacher_prefills_once_and_matches_independent_prompts():
    model = DoryTorchModel.tiny(seed=421)
    prefix = list(range(73))
    examples = [
        (prefix + [84, 85], [1]),
        (prefix + [91, 92, 93], list(range(36))),
        (prefix + [97], [10, 11, 12]),
    ]
    settings = dict(passes=2, top_k=8, chunk_size=32)
    calls = {}

    def record(_model, args, kwargs):
        calls.setdefault(kwargs["cache"], []).append(args[0][0].tolist())

    with model.register_forward_pre_hook(record, with_kwargs=True):
        cached = _precompute_teacher_topk(model, examples, **settings)
    base, *branches = calls.values()
    assert base == [prefix[:32], prefix[32:64]]
    for (prompt, target), chunks in zip(examples, branches, strict=True):
        # A partial chunk stays with the suffix to preserve the original reduction order.
        assert [token for chunk in chunks for token in chunk] == prompt[64:] + target[:-1]

    # One example cannot share a cache. Each reference starts at token zero.
    for example, (ids, values) in zip(examples, cached, strict=True):
        (ref_ids, ref_values), = _precompute_teacher_topk(model, [example], **settings)
        assert ids.shape == values.shape == (len(example[1]), 8)
        assert ids.dtype == torch.int32 and values.dtype == torch.bfloat16
        assert torch.equal(ids, ref_ids)
        assert torch.equal(values, ref_values)


def test_interleaved_teacher_headers_prefill_once_each_and_preserve_order():
    model = DoryTorchModel.tiny(seed=421)
    direct, edit = list(range(100)), list(range(64)) + list(reversed(range(64, 108)))
    examples = [
        (direct + [83, 84], [7]),
        (edit + [91, 92], [2, 3, 4]),
        (direct[:96], [5, 6]),  # Reserve the last prompt token even on a chunk boundary.
        (edit + [95, 96], [11, 12]),
        (direct + [88, 89], [8, 9, 10]),
        ([11, 12], [13]),
    ]
    settings = dict(passes=1, top_k=8, chunk_size=96)
    calls = {}

    def record(_model, args, kwargs):
        calls.setdefault(kwargs["cache"], []).extend(args[0][0].tolist())

    with model.register_forward_pre_hook(record, with_kwargs=True):
        grouped = _precompute_teacher_topk(model, examples, **settings)
    assert list(calls.values()).count(direct[:96]) == list(calls.values()).count(edit[:96]) == 1
    assert len(calls) == len(examples) + 2
    for example, (ids, values) in zip(examples, grouped, strict=True):
        (expected_ids, expected_values), = _precompute_teacher_topk(model, [example], **settings)
        assert torch.equal(ids, expected_ids)
        assert torch.equal(values, expected_values)


@pytest.mark.parametrize("pin_memory", [False, True])
def test_teacher_cache_clone_owns_every_loop_and_slot_tensor(pin_memory):
    model = DoryTorchModel.tiny(seed=1)
    model.set_loops(2)
    with torch.inference_mode():
        base = model.make_cache()
        model(torch.tensor([[1, 2, 3, 4, 5]]), cache=base)
        branch = _clone_teacher_cache(base, model.device, pin_memory=pin_memory)
        assert branch.loops == base.loops == 2
        assert branch.slots.keys() == base.slots.keys()
        for key, slot in base.slots.items():
            copy = branch.slots[key]
            assert type(copy) is type(slot) and copy is not slot
            for field, tensor in vars(slot).items():
                cloned = getattr(copy, field)
                assert cloned.is_pinned() == (pin_memory and torch.cuda.is_available())
                assert cloned.data_ptr() != tensor.data_ptr()
                assert torch.equal(cloned, tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Pinned teacher cache requires CUDA")
def test_cuda_teacher_branches_restore_from_one_pinned_cache(monkeypatch):
    model = DoryTorchModel.tiny(seed=1).cuda()
    common = list(range(64))
    examples = [(common + [65], [1]), (common + [66], [2])]
    copies = []

    def record(cache, device, **kwargs):
        assert device.type == ("cpu" if not copies else "cuda")
        clone = _clone_teacher_cache(cache, device, **kwargs)
        copies.append((cache, clone))
        for key, slot in cache.slots.items():
            for name, tensor in vars(slot).items():
                copied = getattr(clone.slots[key], name)
                assert copied.device == device
                if device.type == "cpu":
                    assert copied.is_pinned()
                assert torch.equal(copied.cpu(), tensor.cpu())
        return clone

    monkeypatch.setattr("blood_bench.dory_train._clone_teacher_cache", record)
    _precompute_teacher_topk(model, examples, passes=1, top_k=8, chunk_size=64)
    (_, host), (source_a, branch_a), (source_b, branch_b) = copies
    assert source_a is source_b is host
    assert branch_a is not branch_b
