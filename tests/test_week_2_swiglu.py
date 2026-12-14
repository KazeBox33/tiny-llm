import mlx.core as mx
import pytest

from extensions import tiny_llm_ext
from tiny_llm import swiglu


@pytest.mark.parametrize("dtype,rtol", [(mx.bfloat16, 0.005), (mx.float16, 0.001), (mx.float32, 1e-5)])
@pytest.mark.parametrize("shape", [(1,), (257,), (1, 1, 3072), (2, 9, 128)])
def test_swiglu_matches_fp32_equation(shape, dtype, rtol):
    mx.random.seed(13)
    gate = mx.random.normal(shape).astype(dtype)
    up = mx.random.normal(shape).astype(dtype)
    out = swiglu(gate, up)
    g = gate.astype(mx.float32)
    expected = g * mx.sigmoid(g) * up.astype(mx.float32)
    assert out.shape == shape and out.dtype == dtype
    assert mx.allclose(out.astype(mx.float32), expected, rtol=rtol, atol=1e-6).item()


def test_swiglu_strided_inputs_and_empty_output():
    gate = mx.array([[-100, -1, 0], [1, 2, 100]], dtype=mx.float32).T
    up = mx.arange(12, dtype=mx.float32).reshape(3, 4)[:, ::2]
    assert mx.allclose(swiglu(gate, up), gate * mx.sigmoid(gate) * up, atol=1e-5).item()
    empty = swiglu(gate[:0], up[:0])
    mx.eval(empty)
    assert empty.shape == (0, 2)


def test_swiglu_rejects_invalid_inputs_and_cpu():
    x = mx.ones((2, 16), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="shape"):
        swiglu(x, x.reshape(16, 2))
    with pytest.raises(ValueError, match="dtype"):
        swiglu(x, x.astype(mx.float32))
    with pytest.raises(ValueError, match="dtype"):
        swiglu(x.astype(mx.int32), x.astype(mx.int32))
    with pytest.raises(RuntimeError, match="GPU-only"):
        mx.eval(tiny_llm_ext.swiglu(x, x, stream=mx.cpu))
