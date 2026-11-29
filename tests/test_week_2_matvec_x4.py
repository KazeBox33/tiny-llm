"""Week 2 Day 3 Task 1: the BF16 x4 schedule, without any model downloads."""

import mlx.core as mx
import numpy as np
import pytest

from tiny_llm.quantize import quantized_matmul, quantized_matmul_vanilla


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 128, 1),
        (1, 256, 96),
        (2, 384, 5),
        (8, 640, 65),
        (9, 256, 9),
        (1, 2560, 1024),
    ],
    ids=[
        "idle-lanes",
        "textbook-shape",
        "partial-quad",
        "second-stride",
        "fallback",
        "qwen4b",
    ],
)
def test_task_1_x4_and_vanilla(m, n, k):
    # Exact integer-valued operands let us check every BF16 output, including
    # rounding, without making one GPU schedule the oracle for the other.
    rng = np.random.default_rng(336)
    x = rng.integers(-3, 4, (m, n)).astype(np.float32)
    codes = rng.integers(0, 16, (k, n), dtype=np.uint32)
    scales = rng.integers(-3, 4, (k, n // 128)).astype(np.float32)
    biases = rng.integers(-5, 6, scales.shape).astype(np.float32)
    restored = (
        codes.astype(np.float32).reshape(k, -1, 128) * scales[..., None]
        + biases[..., None]
    )
    reference = np.einsum("mn,kn->mk", x, restored.reshape(k, n), optimize=False)
    expected = mx.array(reference, dtype=mx.bfloat16)
    shifts = np.arange(8, dtype=np.uint32) * 4
    packed = np.bitwise_or.reduce(codes.reshape(k, -1, 8) << shifts, axis=-1)
    with mx.stream(mx.gpu):
        args = (
            mx.array(scales, mx.bfloat16),
            mx.array(biases, mx.bfloat16),
            128,
            4,
            mx.array(x, mx.bfloat16),
            mx.array(packed),
        )
        actual = quantized_matmul(*args, transpose_b=True, use_simdgroup=True)
        baseline = quantized_matmul_vanilla(*args, transpose_b=True)
        mx.eval(actual, baseline, expected)
    for result in (actual, baseline):
        assert result.shape == (m, k)
        assert result.dtype == mx.bfloat16
        assert mx.array_equal(result, expected).item()
