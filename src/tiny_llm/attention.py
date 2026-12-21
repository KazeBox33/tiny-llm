import mlx.core as mx

from .basics import softmax, linear
from extensions import tiny_llm_ext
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


def scaled_dot_product_attention_grouped(  #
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


def flash_attention(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    factor=mx.rsqrt(query.shape[-1]) if scale is None else mx.array(scale)
    factor=factor.astype(query.dtype)

    *batch_dims,H_q,L,E=query.shape
    *key_batch_dims,H,S,E_key=key.shape

    assert batch_dims == key_batch_dims
    assert value.shape == (*batch_dims, H, S, E)
    assert E == E_key
    assert H_q % H == 0

    query=mx.contiguous(query.reshape(-1,L,E))
    key=mx.contiguous(key.reshape(-1,S,E))
    value=mx.contiguous(value.reshape(-1,S,E))

    is_causal=isinstance(mask, str) and mask=="causal"
    N=query.shape[0]

    if is_causal:
        mask=causal_mask(L,S,mx.float32)
        mask=mx.broadcast_to(mask,(*batch_dims,H_q,L,S))
    elif mask is None:
        mask=mx.zeros((L,S),dtype=mx.float32)
        mask=mx.broadcast_to(mask,(*batch_dims,H_q,L,S))
    else:
        mask=mx.broadcast_to(mask,(*batch_dims,H_q,L,S))

    mask=mx.contiguous(mask.reshape(N,L,S)).astype(mx.float32)

    output=tiny_llm_ext.flash_attention(
        query,
        key,
        value,
        mask,
        factor,
        is_causal=is_causal,
        num_heads=H_q,
        num_kv_heads=H,
    )

    return mx.contiguous(output.reshape(*batch_dims,H_q,L,E))
