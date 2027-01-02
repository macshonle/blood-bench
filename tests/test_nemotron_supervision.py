"""Offline template and teacher alignment checks for Nemotron training."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from blood_bench.supervision import supervised_turns


class LegacyTokenizer:
    chat_template = "fixture"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, tools=None):
        assert tokenize is False
        self.calls.append((messages[0]["role"], add_generation_prompt, tools))
        return "prompt" + (messages[-1]["content"] if messages[-1]["role"] == "assistant" else "")

    def encode(self, text):
        return list(text.encode())


class ThinkingTokenizer(LegacyTokenizer):
    def apply_chat_template(self, messages, *, enable_thinking=True, **kwargs):
        assert enable_thinking is False
        return super().apply_chat_template(messages, **kwargs)


@pytest.mark.parametrize("factory", [ThinkingTokenizer, LegacyTokenizer])
def test_supervision_disables_thinking_for_both_sides_of_mask(factory):
    tok = factory()
    tools = [{"type": "function", "function": {"name": "read"}}]
    rec = {"tools": tools, "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}
    assert supervised_turns(tok, rec, max_seq_len=32) == [(tok.encode("prompt"), tok.encode("y"))]
    assert tok.calls == [("user", True, tools), ("user", False, tools)]


@pytest.mark.parametrize("error", ["unexpected keyword argument 'tools'", "invalid enable_thinking value"])
def test_template_errors_do_not_trigger_a_retry(error):
    tok = ThinkingTokenizer()
    tok.apply_chat_template = Mock(side_effect=TypeError(error))
    rec = {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}
    with pytest.raises(TypeError, match=error):
        supervised_turns(tok, rec, max_seq_len=32)
    assert tok.apply_chat_template.call_count == 1


@pytest.mark.parametrize("factory", [ThinkingTokenizer, LegacyTokenizer])
def test_nemotron_disables_thinking_for_distillation_and_snapshot(factory, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from blood_bench.nemotron_hooks import TinyNemotronMamba2Model
    from blood_bench.nemotron_train import _encode_messages_and_target, capture_nemotron_s0_snapshot

    tok = factory()
    rec = {
        "student_messages": [{"role": "user", "content": "x"}],
        "teacher_messages": [{"role": "system", "content": "guide"}, {"role": "user", "content": "x"}],
        "target_completion": "y",
    }
    for teacher in (False, True):
        assert _encode_messages_and_target(
            tok, rec, student_mode="tiny_anchor", max_seq_len=32, for_teacher=teacher,
        ) == (tok.encode("prompt"), tok.encode("y"))
    capture_nemotron_s0_snapshot(
        TinyNemotronMamba2Model.create(), tok, skill_text="A short guide", out_path=tmp_path / "s0.safetensors",
    )
    assert tok.calls == [("user", True, None), ("system", True, None), ("system", False, None)]


def test_nemotron_teacher_limits_hf_logits_and_matches_full_forward_exactly():
    torch = pytest.importorskip("torch")
    from blood_bench.nemotron_hooks import TinyNemotronMamba2Model
    from blood_bench.nemotron_state import forward_logits
    from blood_bench.nemotron_train import _precompute_nemotron_teacher_topk

    class MockHF(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = TinyNemotronMamba2Model.create(seed=7)
            self.calls = []

        def forward(self, input_ids, *, logits_to_keep=0, use_cache=True):
            assert not use_cache
            self.calls.append((input_ids[0].tolist(), logits_to_keep))
            return SimpleNamespace(logits=self.backbone(input_ids)[:, -logits_to_keep:])

    model = MockHF().eval()
    examples = [([1, 2, 3], [4]), ([5, 6, 7, 8], [9, 10, 11])]
    with torch.inference_mode():
        ids = torch.tensor([[3, 4, 5, 6, 7]])
        full = forward_logits(model.backbone, ids)
        for backend in (model.backbone, model):
            assert torch.equal(forward_logits(backend, ids, logits_to_keep=2), full[:, -2:])
        model.calls.clear()
        cached = _precompute_nemotron_teacher_topk(model, examples, top_k=8)
        assert model.calls == [(prompt + target[:-1], len(target)) for prompt, target in examples]
        for (prompt, target), (indices, values) in zip(examples, cached, strict=True):
            # Original teacher forced the entire completion, then discarded the final prediction.
            full = model.backbone(torch.tensor([prompt + target]))
            ref = full[0, len(prompt) - 1:-1].topk(8)
            assert torch.equal(indices, ref.indices.int())
            assert torch.equal(values, ref.values.bfloat16())
