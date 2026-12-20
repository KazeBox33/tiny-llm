from math import prod
from typing import Any

import mlx.core as mx

from extensions import tiny_llm_ext


def dequantize_weights(
    weight: mx.array, # (1, 3, 320)
    scales: mx.array, # (1,3,320*8//128)
    biases: mx.array, # (1,3,320*8//128)
    group_size: int, # 128
    bits: int,
) -> mx.array:
    """恢复选中的 W4/G128 权重行，保留输入的所有前导维度。"""
    if bits != 4 or group_size != 128:
        raise ValueError("dequantize_weights requires 4-bit weights and group_size=128")
    if weight.ndim < 1 or weight.dtype != mx.uint32:
        raise ValueError("packed weights must have a last dimension and dtype uint32")
    if scales.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16:
        raise ValueError("scales and biases must use bfloat16")
    width = weight.shape[-1] * 8
    group_shape = (*weight.shape[:-1], width // group_size)
    if width % group_size or scales.shape != group_shape or biases.shape != group_shape:
        raise ValueError("scale/bias shapes must match the packed rows and quantization groups")

    # 一个 uint32 从低位到高位依次保存八个四位编码。
    shifts = mx.arange(8, dtype=mx.uint32) * 4
    codes = (weight[..., None] >> shifts) & 0xF # (1,3,320,8)
    codes = codes.reshape(*group_shape, group_size).astype(mx.float32)
    # 在每组内广播缩放和偏移，先用 FP32 恢复，最后统一舍入为 BF16。
    values = (
        codes * scales[..., None].astype(mx.float32)
        + biases[..., None].astype(mx.float32)
    )
    return values.reshape(*weight.shape[:-1], width).astype(mx.bfloat16)


def dequantize_linear(mx_layer: Any) -> mx.array:
    w = mx.dequantize(
        mx_layer.weight,
        mx_layer.scales,
        mx_layer.biases,
        mx_layer.group_size,
        mx_layer.bits,
    )
    return w


class QuantizedWeights:
    def __init__(
        self,
        scales: mx.array, #八个权重公用一个int32
        biases: mx.array,
        group_size: int,
        bits: int,
        weight: mx.array,
        *,
        use_simdgroup_matvec: bool = True,
        use_simdgroup_matmul: bool = False,
        use_mlx_quantized_linear: bool = False,
    ):
        self.scales = scales
        self.biases = biases
        self.group_size = group_size  # 这个项目里 128个权重共用一组 scale/bias
        self.bits = bits  # 表示每个量化值用多少bit
        self.weight = weight
        self.use_simdgroup_matvec = use_simdgroup_matvec
        self.use_simdgroup_matmul = use_simdgroup_matmul
        self.use_mlx_quantized_linear = use_mlx_quantized_linear

    @staticmethod
    def from_mlx_layer(
        mlx_layer: Any, *, use_simdgroup_matvec: bool = True, use_simdgroup_matmul: bool = False,
        use_mlx_quantized_linear: bool = False,
    ) -> "QuantizedWeights":
        return QuantizedWeights(  # 从已经加载好的量化层面提取出量化权重信息
            scales=mlx_layer.scales,
            biases=mlx_layer.biases,
            group_size=mlx_layer.group_size,
            bits=mlx_layer.bits,
            weight=mlx_layer.weight,
            use_simdgroup_matvec=use_simdgroup_matvec,
            use_simdgroup_matmul=use_simdgroup_matmul,
            use_mlx_quantized_linear=use_mlx_quantized_linear,
        )


def quantized_matmul(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
    *,
    use_simd: bool | None = None,
    use_simdgroup: bool | None = None,
) -> mx.array:
    # The current textbook calls the learner fork's use_simd switch use_simdgroup.
    if use_simd is not None and use_simdgroup is not None and use_simd != use_simdgroup:
        raise ValueError("use_simd and use_simdgroup disagree")
    if use_simd is None:
        use_simd = use_simdgroup if use_simdgroup is not None else True
    *batch_dims, hidden_dim = a.shape
    a = a.reshape(-1, hidden_dim)
    scales = mx.contiguous(scales)
    biases = mx.contiguous(biases)
    a = mx.contiguous(a)
    b = mx.contiguous(b)
    return tiny_llm_ext.quantized_matmul(
        scales,
        biases,
        group_size,
        bits,
        a,
        b,
        transpose_b,
        use_simd=use_simd,
    ).reshape(*batch_dims, -1) #reshape 为-1表示自己推断


def quantized_matmul_vanilla(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    """Keep the one-thread-per-output Metal schedule callable as a control."""
    return quantized_matmul(
        scales, biases, group_size, bits, a, b, transpose_b, use_simd=False
    )


def quantized_matvec_custom(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    """Run the decode schedule on at most eight flattened activation rows."""
    if prod(a.shape[:-1]) > 8:
        raise ValueError("quantized_matvec_custom supports at most 8 input rows")
    return quantized_matmul(scales, biases, group_size, bits, a, b, transpose_b, use_simdgroup=True)


def mlx_quantized_linear(
    x: mx.array,
    w: QuantizedWeights,
    bias: mx.array | None = None,
) -> mx.array:
    # w.biases belongs to the quantization groups; bias is per output channel.
    output = mx.quantized_matmul(
        x, w.weight, scales=w.scales, biases=w.biases,
        transpose=True, group_size=w.group_size, bits=w.bits,
    )
    return output if bias is None else output + bias


def quantized_linear(  # 4bit  bf16
    x: mx.array,
    w: QuantizedWeights,
    bias: mx.array | None = None,
) -> mx.array:
    if w.use_mlx_quantized_linear:
        return mlx_quantized_linear(x, w, bias)

    rows = prod(x.shape[:-1])
    args = (w.scales, w.biases, w.group_size, w.bits, x, w.weight)
    if rows <= 8 and w.use_simdgroup_matvec: # 根据行数选择开关
        output = quantized_matvec_custom(*args, transpose_b=True)
    else:
        output = quantized_matmul(
            *args, transpose_b=True, use_simdgroup=rows > 8 and w.use_simdgroup_matmul
        )

    if bias is not None:
        output = output + bias

    return output
