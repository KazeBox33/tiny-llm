"""Week 4, Day 1: start a conversation and decode one model response."""

from collections.abc import Callable, Sequence
from typing import Any

import mlx.core as mx

Message = dict[str, str]
Generate = Callable[[list[Message]], str]


def initial_messages(task: str, system_prompt: str) -> list[Message]:
    """Create the durable beginning of an agent conversation."""

    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must not be empty")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task},
    ]


def generate_response(
    model,
    tokenizer,
    messages: list[Message],
    cache_factory: Callable[[], Sequence[Any]],
    max_tokens: int,
    enable_thinking: bool = False,
) -> str:
    """Decode one action with the course model and a fresh cache."""

    if (
        not isinstance(max_tokens, int)
        or isinstance(max_tokens, bool)
        or max_tokens <= 0
    ):
        raise ValueError("max_tokens must be positive")

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not ids:
        raise ValueError("prompt must encode to at least one token")

    inputs = mx.array(ids, dtype=mx.int32)[None, :]
    output = []
    offset = 0
    caches = cache_factory()
    try:
        for _ in range(max_tokens):
            # Prefill [1, L] once, then only feed the newly selected token.
            logits = model(inputs, offset, caches)
            token = mx.argmax(logits[0, -1]).item()
            if token == tokenizer.eos_token_id:
                break
            output.append(token)
            offset += inputs.shape[1]
            inputs = mx.array([[token]], dtype=mx.int32)
        return tokenizer.decode(output)
    finally:
        for cache in caches:
            cache.release()
