import mlx.core as mx
from extensions import tiny_llm_ext

from .basics import softmax, linear
import math 

def scaled_dot_product_attention_simple(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    if scale is None: #scale 是缩放系数
        scale =1.0/math.sqrt(query.shape[-1])

    scores=query@key.swapaxes(-1,-2)* scale

    if mask is not None:
        scores=scores+mask

    attention_weights=softmax(scores,axis=-1)
    return attention_weights@value

class SimpleMultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        wq: mx.array, #wq 这里的 w 表示的是权重
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
    ):
        self.hidden_size=hidden_size
        self.num_heads=num_heads
        self.head_dim=hidden_size//num_heads

        self.wq=wq
        self.wk=wk
        self.wv=wv
        self.wo=wo


    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        q=linear(query,self.wq) #没办法，推理的linear 并不带权重
        k=linear(key,self.wk)
        v=linear(value,self.wv)

        *batch_dims,seq_len,_=q.shape

        q=q.reshape(*batch_dims,seq_len,self.num_heads,self.head_dim)
        k=k.reshape(*batch_dims,seq_len,self.num_heads,self.head_dim)
        v=v.reshape(*batch_dims,seq_len,self.num_heads,self.head_dim)

        q=q.swapaxes(-3,-2)
        k=k.swapaxes(-3,-2)
        v=v.swapaxes(-3,-2)
        
        attention_output=scaled_dot_product_attention_simple(q,k,v,mask=mask)
        attention_output=attention_output.swapaxes(-3,-2)
        attention_output=attention_output.reshape(*batch_dims,seq_len,self.hidden_size)

        return linear(attention_output,self.wo)


def causal_mask(L: int, S: int, dtype: mx.Dtype) -> mx.array:
    """为当前块的 L 个 Query 和包含历史前缀的 S 个 Key 构造加性掩码。"""
    if L > S:
        raise ValueError("causal attention requires S >= L")

    # 块内第 i 行对应绝对位置 prefix_len + i，可看到此前的所有 Key 和自身。
    prefix_len = S - L
    visible = mx.tri(L, S, k=prefix_len, dtype=mx.bool_)
    return mx.where(visible, mx.array(0, dtype=dtype), mx.array(-mx.inf, dtype=dtype))


def scaled_dot_product_attention_grouped(  # k v 复用头
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    if scale is None:
        scale=1.0/math.sqrt(query.shape[-1])

    expected_shape=query.shape

    *batch_dims,H_q,L,D=query.shape
    H,S,_=key.shape[-3:]
    n_repeats=H_q//H

    query=query.reshape(*batch_dims,H,n_repeats,L,D)
    key=key.reshape(*batch_dims,H,1,S,D)
    value=value.reshape(*batch_dims,H,1,S,D)

    scores=query@key.swapaxes(-1,-2) *scale

    fully_masked = None
    if isinstance(mask, str):
        if mask != "causal":
            raise ValueError(f"unsupported attention mask: {mask}")
        scores = scores + causal_mask(L, S, scores.dtype)
    elif mask is not None:
        mask = mx.broadcast_to(mask, (*batch_dims, H_q, L, S))
        mask = mask.reshape(*batch_dims, H, n_repeats, L, S)
        # Avoid softmax(-inf, ..., -inf); empty rows contribute no value.
        fully_masked = mx.all(mask == -mx.inf, axis=-1, keepdims=True)
        scores = mx.where(fully_masked, 0, scores + mask)

    attention_weights = softmax(scores, axis=-1)
    if fully_masked is not None:
        attention_weights = mx.where(fully_masked, 0, attention_weights)
    output = attention_weights @ value
    return output.reshape(expected_shape)


def paged_attention(
    query: mx.array,
    key_pages: mx.array,
    value_pages: mx.array,
    block_table: mx.array,
    context_lens: mx.array,
    page_size: int,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    """Read paged K/V directly through the request-local block table."""
    if query.ndim != 4:
        raise ValueError("query must be 4D [B, H_q, L, D]")
    if (
        key_pages.ndim != 4
        or value_pages.ndim != 4
        or key_pages.shape != value_pages.shape
    ):
        raise ValueError("K/V pages must share shape [P, H_kv, page_size, D]")
    if block_table.ndim != 2 or context_lens.ndim != 1:
        raise ValueError("block_table and context_lens must have ranks 2 and 1")
    if block_table.dtype != mx.int32 or context_lens.dtype != mx.int32:
        raise ValueError("block_table and context_lens must be int32")
    if type(page_size) is not int or page_size <= 0:
        raise ValueError("page_size must be a positive integer")
    if mask is not None and not (isinstance(mask, str) and mask == "causal"):
        raise ValueError("paged attention supports only mask=None or mask='causal'")

    batch, query_heads, length, dim = query.shape
    page_count, kv_heads, stored_page_size, page_dim = key_pages.shape
    if (
        min(
            batch,
            query_heads,
            length,
            dim,
            page_count,
            kv_heads,
            stored_page_size,
            page_dim,
        )
        <= 0
    ):
        raise ValueError("paged attention dimensions must be positive")
    if query_heads % kv_heads != 0:
        raise ValueError("query heads must be divisible by K/V heads")
    if stored_page_size != page_size or page_dim != dim:
        raise ValueError("page size or head dimension does not match query")
    if block_table.shape[0] != batch or context_lens.shape[0] != batch:
        raise ValueError("query and paged metadata batch sizes must match")
    if block_table.shape[1] <= 0:
        raise ValueError("block_table must contain at least one page slot")
    if query.dtype != key_pages.dtype or query.dtype != value_pages.dtype:
        raise ValueError("query and K/V pages must have the same dtype")
    if query.dtype not in (mx.float32, mx.bfloat16):
        raise ValueError("paged attention supports float32 or bfloat16 inputs")
    if dim > 128:
        raise ValueError("paged attention supports head dimensions up to 128")

    # Validate page ownership and live lengths before passing metadata to Metal.
    context_values = context_lens.tolist()
    block_rows = block_table.tolist()
    live_page_ids: set[int] = set()
    for batch_idx, (context_len, row) in enumerate(
        zip(context_values, block_rows, strict=True)
    ):
        if context_len < 0:
            raise ValueError(f"context_lens[{batch_idx}] must be nonnegative")
        live_pages = (context_len + page_size - 1) // page_size
        if live_pages > block_table.shape[1]:
            raise ValueError(f"context_lens[{batch_idx}] is not covered by block_table")
        for logical_page, page_id in enumerate(row):
            if logical_page < live_pages:
                if page_id < 0 or page_id >= page_count:
                    raise ValueError(f"live page id {page_id} is outside page storage")
                if page_id in live_page_ids:
                    raise ValueError(f"live page id {page_id} is aliased")
                live_page_ids.add(page_id)
            elif page_id != -1:
                raise ValueError("unused block_table entries must be -1")
        if 0 < context_len < length:
            raise ValueError("an active context must be at least as long as the query")

    factor = dim**-0.5 if scale is None else float(scale)
    q = mx.contiguous(query.reshape(batch * query_heads, length, dim))
    result = tiny_llm_ext.paged_attention(
        q,
        mx.contiguous(key_pages),
        mx.contiguous(value_pages),
        mx.contiguous(block_table),
        mx.contiguous(context_lens),
        factor,
        mask == "causal",
        kv_heads,
        query_heads,
    )
    return mx.contiguous(result.reshape(batch, query_heads, length, dim))
