import mlx.core as mx
import pytest

from extensions import tiny_llm_ext
from tiny_llm import FastRMSNorm


@pytest.mark.parametrize("dim", [1, 16, 129, 2560, 4096, 4097, 8193])
def test_rmsnorm_paths_match_fp32_equation(dim):
    mx.random.seed(5)
    # Strides, distinct rows, and non-unit weights expose indexing errors.
    x = mx.random.normal((2, dim, 3)).astype(mx.bfloat16).transpose(0, 2, 1)
    weight = mx.random.normal((2 * dim,)).astype(mx.bfloat16)[::2]
    op = FastRMSNorm(dim, weight, eps=0.25)
    out = op(x)
    xf = x.astype(mx.float32)
    expected = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 0.25) * weight
    assert out.shape == x.shape and out.dtype == mx.bfloat16
    assert mx.allclose(out.astype(mx.float32), expected, atol=1e-5, rtol=5e-3).item()
    assert op.dispatch_counts == {"register_cached": int(dim <= 4096), "fixed_width_fallback": int(dim > 4096)}


def test_rmsnorm_single_nonzero_tail():
    dim = 4097
    x = mx.zeros((2, dim), dtype=mx.bfloat16)
    x[1, -1] = 64
    out = FastRMSNorm(dim, mx.ones((dim,), dtype=x.dtype))(x)
    assert mx.all(out[0] == 0).item()
    assert mx.all(out[1, :-1] == 0).item()
    assert out[1, -1].item() == 64


def test_rmsnorm_validation():
    x = mx.ones((2, 16), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="weight"):
        tiny_llm_ext.rms_norm(x, x, 1e-5)
    with pytest.raises(ValueError, match="dtype"):
        tiny_llm_ext.rms_norm(x, mx.ones((16,)), 1e-5)
    with pytest.raises(RuntimeError, match="GPU-only"):
        mx.eval(tiny_llm_ext.rms_norm(x, x[0], 1e-5, stream=mx.cpu))
