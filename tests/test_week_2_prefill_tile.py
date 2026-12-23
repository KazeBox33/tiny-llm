"""Day 4 Task 1: exercise the named BF16 kernel, not the model's scalar fallback."""

from pathlib import Path
import subprocess

import mlx.core as mx
import numpy as np
import pytest

from extensions import tiny_llm_ext
from tiny_llm.quantize import quantized_matmul, quantized_matmul_vanilla


def bf16_bits(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def expand(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    exe = tmp_path_factory.mktemp("metal") / "tile"
    src = Path(__file__).parent / "metal/run_prefill_tile.swift"
    subprocess.run(["xcrun", "swiftc", str(src), "-o", str(exe)], check=True)
    return [exe, Path(tiny_llm_ext.__file__).with_name("tiny_llm_ext.metallib")]


@pytest.mark.parametrize(
    "m,n,k",
    [
        (10, 256, 97), (32, 128, 32), (65, 384, 37), (33, 128, 1),
        # Compare public dispatch with the original 32x32 tile and NumPy.
        (9, 128, 64), (32, 256, 128), (33, 128, 64), (63, 384, 64),
        (64, 256, 128), (65, 384, 128), (128, 128, 64), (129, 256, 192),
        # A complete 8x8 region of 128x64 tiles followed by a one-token tail.
        (1025, 128, 512),
    ],
)
def test_named_prefill_kernel(runner, m, n, k):
    rng = np.random.default_rng(336)
    x = bf16_bits(rng.integers(-16, 17, (m, n)) / 8)
    codes = rng.integers(0, 16, (k, n), dtype=np.uint32)
    packed = np.bitwise_or.reduce(
        codes.reshape(k, -1, 8) << (4 * np.arange(8, dtype=np.uint32)), axis=-1
    )
    scales = bf16_bits(rng.integers(1, 7, (k, n // 128)) / 4)
    biases = bf16_bits(rng.integers(-16, 1, scales.shape) / 2)
    # Exercise rounding during tile reconstruction in addition to the exact dyadic fixtures.
    if m == 33:
        scales.fill(bf16_bits(0.10009765625).item())

    data = b"".join(t.tobytes() for t in (scales, biases, x, packed))
    out = subprocess.run([*runner, str(m), str(n), str(k)], input=data,
                         stdout=subprocess.PIPE, check=True).stdout
    end = 256 + 2*m*k
    assert out[:256] == b"\xa5" * 256
    assert out[end:] == b"\xa5" * (2 * (32*k + 32))
    actual = np.frombuffer(out[256:end], dtype=np.uint16).reshape(m, k)

    w = codes.reshape(k, -1, 128) * expand(scales)[..., None] + expand(biases)[..., None]
    w = expand(bf16_bits(w.reshape(k, n)))
    expected = np.einsum("mn,kn->mk", expand(x), w, optimize=False)
    np.testing.assert_array_equal(actual, bf16_bits(expected))
    s, b, a = [mx.array(expand(t)).astype(mx.bfloat16) for t in (scales, biases, x)]
    tiled = quantized_matmul(s, b, 128, 4, a, mx.array(packed), True, use_simdgroup=True)
    np.testing.assert_array_equal(expand(actual), np.asarray(tiled.astype(mx.float32)))
    scalar = quantized_matmul_vanilla(s, b, 128, 4, a, mx.array(packed), True)
    if m == 33:  # A scalar fallback cannot reproduce this fixture's rounded tile.
        assert np.any(expand(actual) != np.asarray(scalar.astype(mx.float32)))
    else:
        np.testing.assert_array_equal(expand(actual), np.asarray(scalar.astype(mx.float32)))
