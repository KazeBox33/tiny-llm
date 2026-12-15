import mlx.core as mx

from extensions import tiny_llm_ext


_NO_ATTENTION_MASK = mx.zeros((1,), dtype=mx.float32)
DENSE_PREFILL_MIN_QUERY = 9


class FastRMSNorm:
    def __init__(self, dim: int, weight: mx.array, eps: float = 1e-5):
        self.dim = dim
        self.weight = weight
        self.eps = eps
        self.dispatch_counts = {
            "register_cached": 0,
            "fixed_width_fallback": 0,
        }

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
        if not isinstance(offset, mx.array) or offset.ndim == 0 or offset.dtype != mx.int32:
            offset = self.prepare_offsets(offset, x.shape[0])
        return tiny_llm_ext.rope(x, offset, self.dims, self.base, self.traditional)


def swiglu(gate: mx.array, up: mx.array) -> mx.array:
    """Fuse SiLU(gate) and the elementwise product with up."""
    return tiny_llm_ext.swiglu(gate, up)


def scaled_dot_product_attention(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float,
    mask: mx.array | str | None = None,
) -> mx.array:
    pass


def decode_attention_custom(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float,
    mask: mx.array | str | None = None,
) -> mx.array:
    # The bounded decode experiment is not learner-owned. Keep this compatibility
    # name on the readable path for Week 3 callers.
    return scaled_dot_product_attention(query, key, value, scale, mask)

def _prepare_dense_attention_inputs(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    mask: mx.array | str | None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, bool, bool]:
    """Validate and flatten grouped-query inputs for the tiled prefill kernel."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("dense attention expects [B,H,L,D] query, key, and value")
    batch_size, num_heads, query_length, head_dim = query.shape
    key_batch_size, num_kv_heads, context_length, key_head_dim = key.shape
    if batch_size != key_batch_size or key.shape != value.shape:
        raise ValueError("query, key, and value batch dimensions must match")
    if min(num_heads, num_kv_heads, context_length) < 1 or head_dim != key_head_dim or num_heads % num_kv_heads != 0:
        raise ValueError("incompatible grouped-query attention shapes")
    if mask is not None and not isinstance(mask, (str, mx.array)):
        raise ValueError("expected a causal or additive attention mask")
>>>>>>> fa43164 (Implement Week 2 Day 6 tiled BF16 prefill attention with online softmax)
    if isinstance(mask, str) and mask != "causal":
        raise ValueError(f"unsupported attention mask: {mask}")

    query = mx.contiguous(query.reshape(batch_size * num_heads, query_length, head_dim))
    key = mx.contiguous(
        key.reshape(batch_size * num_kv_heads, context_length, head_dim)
    )
    value = mx.contiguous(
        value.reshape(batch_size * num_kv_heads, context_length, head_dim)
    )
    is_causal = isinstance(mask, str) and mask == "causal"
    has_mask = isinstance(mask, mx.array)
    if has_mask:
        mask = mx.broadcast_to(
            mask, (batch_size, num_heads, query_length, context_length)
        )
        mask = mx.contiguous(
            mask.astype(mx.float32).reshape(
                batch_size * num_heads, query_length, context_length
            )
        )
    else:
        mask = _NO_ATTENTION_MASK
    return query, key, value, mask, is_causal, has_mask


def dense_prefill_attention_mma(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float,
    mask: mx.array | str | None = None,
) -> mx.array:
    """Run the learner-owned BQ32/BK16 online-softmax prefill kernel."""
    from extensions.tiny_llm_ext import _ext as tiny_llm_ext_private

    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("dense attention expects [B,H,L,D] query, key, and value")
    expected_shape = query.shape
    _, num_heads, query_length, head_dim = query.shape
    num_kv_heads = key.shape[1]
    if any(x.dtype != mx.bfloat16 for x in (query, key, value)) or head_dim != 128:
        raise ValueError("tiled dense prefill requires BF16 query/key/value with D=128")
    if query_length < DENSE_PREFILL_MIN_QUERY:
        raise ValueError(f"tiled dense prefill requires L >= {DENSE_PREFILL_MIN_QUERY}")
    query, key, value, mask, is_causal, has_mask = _prepare_dense_attention_inputs(
        query, key, value, mask
    )
    result = tiny_llm_ext_private._dense_attention_prefill_mma(
        query,
        key,
        value,
        mask,
        scale,
        is_causal,
        has_mask,
        num_heads,
        num_kv_heads,
    )
    return result.reshape(expected_shape)
