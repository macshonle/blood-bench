"""Render action supervision exactly at assistant-turn boundaries.

Each assistant turn is an independently masked training example. The model sees
the full causal prefix. No loss is computed on user, tool or earlier turns.
"""

from __future__ import annotations

from typing import Any

from .dory_server import render_dory_chat


def encode_text(tokenizer: Any, text: str) -> list[int]:
    # Both HF and tokenizers.Tokenizer can add special tokens already present
    # in a rendered chat. DoryTokenizer always disables that behavior.
    if hasattr(tokenizer, "get_vocab"):
        encoded = tokenizer.encode(text, add_special_tokens=False)
    else:
        encoded = tokenizer.encode(text)
    return list(getattr(encoded, "ids", encoded))


def render_chat_template(tokenizer: Any, messages: list, **kwargs: Any) -> str:
    """Disable reasoning for all training prompts, including masked assistant history."""
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False, **kwargs)
    except TypeError as exc:
        if "unexpected keyword argument 'enable_thinking'" not in str(exc).replace('"', "'"):
            raise
        return tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)


def supervised_turns(tokenizer: Any, rec: dict, *, max_seq_len: int) -> list[tuple[list[int], list[int]]]:
    messages = rec["messages"]
    tools = rec.get("tools")

    def render(prefix: list, generate: bool) -> str:
        if getattr(tokenizer, "chat_template", None):
            return render_chat_template(tokenizer, prefix, tools=tools, add_generation_prompt=generate)
        return render_dory_chat(prefix, tools=tools, add_generation_prompt=generate)

    samples = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        calls = message.get("tool_calls") or []
        if not calls and not (message.get("content") or "").strip():
            continue
        if not index:
            raise ValueError("missing_prompt")
        prompt = render(messages[:index], True)
        full = render(messages[:index + 1], False)
        if not full.startswith(prompt):
            raise ValueError("incompatible_chat_template")
        target = full[len(prompt):]
        if any(call["function"]["name"] not in target for call in calls):
            raise ValueError("chat_template_dropped_action")
        source_ids, target_ids = encode_text(tokenizer, prompt), encode_text(tokenizer, target)
        if not source_ids or not target_ids:
            raise ValueError("empty_supervision")
        if max_seq_len > 0 and len(source_ids) + len(target_ids) > max_seq_len:
            raise ValueError("over_token_budget")
        samples.append((source_ids, target_ids))
    if not samples:
        raise ValueError("no_assistant_targets")
    return samples
