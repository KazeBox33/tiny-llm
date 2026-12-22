"""Ragged batches on both sides of the Day 5 prefill dispatch boundary."""

import mlx.core as mx
import pytest

from tiny_llm.attention import paged_attention, scaled_dot_product_attention_grouped


@pytest.mark.parametrize("length", [8, 9, 65])
@pytest.mark.parametrize("mask", ["causal", None])
def test_ragged_prefill_with_idle_slot(length, mask):
    mx.random.seed(length)
    page_size = 23  # A 32-key tile can span three pages.
    contexts = [length + 37, 0, length]
    width = (max(contexts) + page_size - 1) // page_size
    table = [[-1] * width for _ in contexts]
    shape = (2 * width + 1, 2, page_size, 128)
    keys = mx.full(shape, float("nan"), dtype=mx.bfloat16)
    values = mx.full(shape, float("nan"), dtype=mx.bfloat16)
    query = mx.random.normal((3, 4, length, 128)).astype(mx.bfloat16)
    expected = []
    for batch, context in enumerate(contexts):
        q = query[batch : batch + 1]
        if not context:
            expected.append(mx.zeros_like(q))
            continue
        k = mx.random.normal((1, 2, context, 128)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, context, 128)).astype(mx.bfloat16)
        for page, start in enumerate(range(0, context, page_size)):
            # Interleave the live requests, leaving unused slots poisoned.
            physical = 2 * page + batch // 2
            table[batch][page] = physical
            n = min(page_size, context - start)
            keys[physical, :, :n] = k[0, :, start : start + n]
            values[physical, :, :n] = v[0, :, start : start + n]
        expected.append(scaled_dot_product_attention_grouped(q, k, v, mask=mask))

    actual = paged_attention(
        query, keys, values, mx.array(table), mx.array(contexts), page_size, mask=mask
    )
    mx.eval(actual)
    assert mx.array_equal(actual[1], mx.zeros_like(actual[1])).item()
    assert mx.allclose(actual, mx.concatenate(expected), rtol=0.02, atol=0.02).item()
