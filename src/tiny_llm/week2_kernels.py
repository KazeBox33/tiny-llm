import mlx.core as mx

from extensions import tiny_llm_ext


class FastRMSNorm:
    def __init__(self, dim: int, weight: mx.array, eps: float = 1e-5):
        self.dim = dim
        self.weight = weight
        self.eps = eps
        self.dispatch_counts = {"register_cached": 0, "fixed_width_fallback": 0}

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim == 0 or x.shape[-1] != self.dim:
            raise ValueError(f"FastRMSNorm expects a final dimension of {self.dim}")
        out = tiny_llm_ext.rms_norm(x, self.weight.astype(x.dtype), self.eps)
        # MLX is lazy: these count requested paths, not completed GPU launches.
        path = "register_cached" if self.dim <= 4096 else "fixed_width_fallback"
        self.dispatch_counts[path] += 1
        return out


class FastRoPE:
    def __init__(self, dims: int, seq_len: int, base: int = 10000, traditional: bool = False):
        if dims <= 0 or dims % 2:
            raise ValueError("FastRoPE requires a positive even head dimension")
        self.dims = dims
        self.seq_len = seq_len
        self.base = base
        self.traditional = traditional

    @staticmethod
    def prepare_offsets(offset: int | list[int] | mx.array, batch_size: int) -> mx.array:
        if isinstance(offset, int):
            return mx.array([offset] * batch_size, dtype=mx.int32)
        if not isinstance(offset, mx.array):
            offset = mx.array(offset)
        if not mx.issubdtype(offset.dtype, mx.integer):
            raise ValueError("FastRoPE offsets must be integers")
        if offset.ndim == 0:
            offset = mx.broadcast_to(offset, (batch_size,))
        if offset.shape != (batch_size,):
            raise ValueError("FastRoPE needs one offset per batch row")
        return mx.contiguous(offset.astype(mx.int32))

    def __call__(self, x: mx.array, offset: int | list[int] | mx.array = 0) -> mx.array:
        if x.ndim != 4 or x.shape[-1] != self.dims:
            raise ValueError(f"FastRoPE expects [B, L, H, {self.dims}]")
        # The model already prepared this vector once for all Q/K projections.
        if not isinstance(offset, mx.array) or offset.ndim == 0 or offset.dtype != mx.int32:
            offset = self.prepare_offsets(offset, x.shape[0])
        return tiny_llm_ext.rope(x, offset, self.dims, self.base, self.traditional)


def swiglu(gate: mx.array, up: mx.array) -> mx.array:
    """Fuse SiLU(gate) and the elementwise product with up."""
    return tiny_llm_ext.swiglu(gate, up)
