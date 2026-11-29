"""Week 2 Day 3 Task 2: distinguish the matvec contract from linear dispatch."""

from math import prod
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import pytest

from tiny_llm import quantize as q


@pytest.fixture
def layer():
    weight = mx.sin(mx.arange(8 * 128, dtype=mx.float32)).reshape(8, 128)
    packed, scales, biases = mx.quantize(weight.astype(mx.bfloat16), group_size=128, bits=4)
    return SimpleNamespace(weight=packed, scales=scales, biases=biases, group_size=128, bits=4)


@pytest.mark.parametrize(
    "shape,enabled,expect_matvec",
    [
        ((128,), True, True),
        ((1, 128), True, True),
        ((2, 4, 128), True, True),
        ((2, 4, 128), False, False),
        ((1, 9, 128), True, False),
        ((3, 3, 128), True, False),
    ],
)
def test_linear_routes_flattened_rows_and_restores_shape(layer, shape, enabled, expect_matvec):
    weights = (q.QuantizedWeights.from_mlx_layer(layer) if enabled else
               q.QuantizedWeights.from_mlx_layer(layer, use_simdgroup_matvec=False))
    x = mx.cos(mx.arange(prod(shape), dtype=mx.float32)).reshape(shape).astype(mx.bfloat16)
    bias = mx.arange(8, dtype=mx.bfloat16)
    with (
        patch.object(q, "quantized_matvec_custom", wraps=q.quantized_matvec_custom) as matvec,
        patch.object(q.tiny_llm_ext, "quantized_matmul", wraps=q.tiny_llm_ext.quantized_matmul) as native,
    ):
        actual = q.quantized_linear(x, weights, bias)
        mx.eval(actual)
    assert matvec.call_count == int(expect_matvec)
    native.assert_called_once()
    assert native.call_args.args[4].shape == (prod(shape[:-1]), 128)
    assert native.call_args.kwargs["use_simd"] is expect_matvec
    expected = mx.quantized_matmul(x, layer.weight, layer.scales, layer.biases,
                                   transpose=True, group_size=128, bits=4) + bias
    assert actual.shape == (*shape[:-1], 8)
    assert actual.dtype == mx.bfloat16
    assert mx.allclose(actual, expected, rtol=2e-2, atol=5e-1).item()


def test_direct_matvec_rejects_nine_rows_before_native_call(layer):
    x = mx.zeros((3, 3, 128), dtype=mx.bfloat16)
    with patch.object(q.tiny_llm_ext, "quantized_matmul") as native:
        with pytest.raises(ValueError, match="at most 8"):
            q.quantized_matvec_custom(layer.scales, layer.biases, 128, 4, x, layer.weight, True)
    native.assert_not_called()
