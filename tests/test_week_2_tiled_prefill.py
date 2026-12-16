import math
from unittest.mock import patch

import mlx.core as mx
import pytest

from extensions.tiny_llm_ext import _ext
from tiny_llm import dense_prefill_attention_mma
from tiny_llm.kv_cache import TinyKvFullCache
from tiny_llm.qwen3_week2 import Qwen3MultiHeadAttention


@pytest.mark.parametrize(
    "batch,hq,hkv,length,context",
    [(1, 4, 2, 33, 47), (2, 6, 2, 9, 17), (1, 2, 2, 32, 32), (1, 4, 1, 65, 128)],
)
def test_tiled_causal_matches_mlx(batch, hq, hkv, length, context):
    mx.random.seed(42)

    def input_heads(heads, rows):
        # Model layout just after RoPE: transpose leaves non-contiguous views.
        x = mx.random.normal((batch, rows, heads, 128)).astype(mx.bfloat16)
        return x.transpose(0, 2, 1, 3)

    q = input_heads(hq, length)
    k, v = input_heads(hkv, context), input_heads(hkv, context)
    actual = dense_prefill_attention_mma(q, k, v, 128**-0.5, "causal")
    expected = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32),
        scale=128**-0.5, mask="causal",
    ).astype(mx.bfloat16)
    assert actual.shape == q.shape and actual.dtype == mx.bfloat16
    assert mx.allclose(actual, expected, rtol=0.02, atol=0.02).item()


def test_later_tile_raises_max_and_rescales_both_sums():
    # The second tile has just one key. Its score is 5 instead of 3.
    q = mx.ones((1, 1, 9, 128), dtype=mx.bfloat16)
    k = mx.full((1, 1, 17, 128), 3, dtype=mx.bfloat16)
    v = mx.full(k.shape, 2, dtype=mx.bfloat16)
    k[:, :, -1, :] = 5
    v[:, :, -1, :] = 10
    out = dense_prefill_attention_mma(q, k, v, scale=1 / 128)
    old_mass = 16 * math.exp(-2)
    expected = (old_mass * 2 + 10) / (old_mass + 1)
    assert mx.allclose(out.astype(mx.float32), mx.array(expected), atol=0.02).item()


def test_tiled_prefill_rejects_incompatible_inputs():
    q = mx.ones((1, 4, 9, 128), dtype=mx.bfloat16)
    k = mx.ones((1, 2, 16, 128), dtype=mx.bfloat16)
    for bad_q, bad_k, bad_v in (
        (q[:, :, :8], k, k),
        (q[:, :3], k, k),
        (q[:, :, :, :64], k, k),
        (q, k, k.astype(mx.float32)),
        (q, k, k[:, :, :15]),
        (q, k[:0], k[:0]),
    ):
        with pytest.raises(ValueError):
            dense_prefill_attention_mma(bad_q, bad_k, bad_v, 0.1)
    with pytest.raises(RuntimeError, match="GPU-only"):
        mx.eval(_ext._dense_attention_prefill_mma(
            q[0], k[0], k[0], mx.zeros((1,)), 0.1, True, False, 4, 2, stream=mx.cpu
        ))


def _uniform_attention(dim=128, dtype=mx.bfloat16, enabled=True):
    # Zero Q/K make the result an independently checkable average of visible V rows.
    width = 2 * dim
    return Qwen3MultiHeadAttention(
        hidden_size=width, num_heads=2, num_kv_heads=1, head_dim=dim,
        wq=mx.zeros((width, width), dtype=dtype), wk=mx.zeros((dim, width), dtype=dtype),
        wv=mx.eye(width, dtype=dtype)[:dim], wo=mx.eye(width, dtype=dtype),
        q_norm=mx.ones((dim,), dtype=dtype), k_norm=mx.ones((dim,), dtype=dtype),
        max_seq_len=32, use_tiled_prefill_attention=enabled,
    )


@pytest.mark.parametrize("capacity", [None, 24])
def test_attention_routes_cached_chunks_and_decode(capacity):
    attention = _uniform_attention()
    cache = TinyKvFullCache(capacity=capacity)
    with patch.object(_ext, "_dense_attention_prefill_mma", wraps=_ext._dense_attention_prefill_mma) as op:
        for start, length, calls in [(0, 8, 0), (8, 9, 1), (17, 1, 1)]:
            positions = mx.arange(start, start + length, dtype=mx.float32)[None, :, None]
            x = mx.broadcast_to(positions, (1, length, 256)).astype(mx.bfloat16)
            out = attention(x, start, cache, mask="causal" if length > 1 else None)
            assert out.shape == x.shape and out.dtype == x.dtype
            assert mx.allclose(out, positions / 2).item()
            assert cache.offset == start + length
            assert op.call_count == calls
    assert attention.attention_dispatch_counts == {
        "readable": 2, "tiled_prefill_fallback": 2, "tiled_prefill": 1,
    }


@pytest.mark.parametrize("length", [8, 9])
def test_additive_mask_broadcast_and_empty_rows(length):
    attention = _uniform_attention()
    cache = TinyKvFullCache()
    # Position 16 is the only key in the second tile. Share the mask across batches and heads.
    x = mx.broadcast_to(mx.arange(17)[None, :, None], (2, 17, 256)).astype(mx.bfloat16)
    start = 17 - length
    attention(x[:, :start], 0, cache, mask="causal")
    mask = mx.full((length, 17), -mx.inf)
    mask[1, 16] = 0
    mask[2, 0] = 0
    mask[2, 16] = math.log(3)
    out = attention(x[:, start:], start, cache, mask=mask)
    assert mx.all(mx.isfinite(out)).item()
    assert mx.all(out[:, 0] == 0).item()
    assert mx.all(out[:, 1] == 16).item()
    assert mx.allclose(out[:, 2], mx.array(12.0), atol=0.05).item()


@pytest.mark.parametrize("dim,dtype,enabled", [
    (64, mx.bfloat16, True), (128, mx.float32, True), (128, mx.bfloat16, False),
])
def test_readable_attention_for_unsupported_or_disabled_tiling(dim, dtype, enabled):
    attention = _uniform_attention(dim, dtype, enabled)
    control = _uniform_attention(dim, dtype, enabled=False)
    mx.random.seed(42)
    x = mx.random.normal((1, 9, 2 * dim)).astype(dtype)
    out = attention(x, 0, TinyKvFullCache())
    expected = control(x, 0, TinyKvFullCache())
    assert out.dtype == dtype and mx.array_equal(out, expected).item()
    assert attention.attention_dispatch_counts == {
        "readable": 1, "tiled_prefill_fallback": int(enabled), "tiled_prefill": 0,
    }
