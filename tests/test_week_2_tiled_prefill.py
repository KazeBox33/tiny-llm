import math

import mlx.core as mx
import pytest

from extensions.tiny_llm_ext import _ext
from tiny_llm import dense_prefill_attention_mma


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
