import mlx.core as mx
import pytest

from extensions import tiny_llm_ext
from tiny_llm import FastRoPE, RoPE


@pytest.mark.parametrize("traditional", [False, True])
@pytest.mark.parametrize("offset,starts", [
    (3, [3, 3]),
    ([3, 7], [3, 7]),
    (mx.array(3), [3, 3]),
    (mx.array([3, 0, 7, 0])[::2], [3, 7]),
])
def test_rope_matches_readable_rotation(traditional, offset, starts):
    mx.random.seed(9)
    x = mx.random.normal((2, 4, 5, 16)).astype(mx.bfloat16)
    actual = FastRoPE(16, 32, traditional=traditional)(x, offset)
    readable = RoPE(16, 32, traditional=traditional)
    expected = mx.concatenate([readable(x[b : b + 1], slice(p, p + 4)) for b, p in enumerate(starts)])
    assert actual.shape == x.shape and actual.dtype == x.dtype
    assert mx.allclose(actual, expected, rtol=0.02, atol=0.02).item()


@pytest.mark.parametrize("length,heads,dim", [(4, 2, 16), (1, 8, 128), (5, 17, 128), (2, 1, 6)])
def test_rope_matches_mlx_for_strided_heads_and_per_row_positions(length, heads, dim):
    mx.random.seed(10)
    x = mx.random.normal((2, heads, length, dim)).astype(mx.bfloat16)
    offsets = mx.array([128, 32768 - length], dtype=mx.int32)
    actual = FastRoPE(dim, 32768, base=1000000)(x.transpose(0, 2, 1, 3), offsets)
    expected = mx.fast.rope(x, dim, traditional=False, base=1000000, scale=1.0, offset=offsets)
    assert mx.allclose(actual.transpose(0, 2, 1, 3), expected, rtol=0.02, atol=0.02).item()


def test_rope_validation():
    x = mx.ones((2, 4, 2, 16), dtype=mx.bfloat16)
    offsets = mx.array([3, 7])
    with pytest.raises(ValueError, match="even"):
        FastRoPE(15, 32)
    with pytest.raises(ValueError, match="offset"):
        FastRoPE(16, 32)(x, [3])
    with pytest.raises(ValueError, match="offset"):
        tiny_llm_ext.rope(x, offsets.astype(mx.float32), 16, 10000)
    with pytest.raises(ValueError, match="base"):
        tiny_llm_ext.rope(x, offsets, 16, 0)
    with pytest.raises(RuntimeError, match="GPU-only"):
        mx.eval(tiny_llm_ext.rope(x, offsets, 16, 10000, stream=mx.cpu))
