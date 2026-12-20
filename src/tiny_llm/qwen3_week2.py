from dataclasses import dataclass, replace

import mlx.core as mx
from .basics import linear, silu
from .attention import scaled_dot_product_attention_grouped
from .layer_norm import RMSNorm
from .week2_kernels import (
    DENSE_PREFILL_MIN_QUERY,
    FastRMSNorm,
    FastRoPE,
    dense_prefill_attention_mma,
    swiglu,
)
from .positional_encoding import RoPE
from typing import Any
from .embedding import Embedding, QuantizedEmbedding
from .quantize import QuantizedWeights, dequantize_linear, quantized_linear
from .kv_cache import TinyKvCache, TinyKvFullCache


@dataclass(frozen=True)
class Week2CheckpointFeatures:
    quantized_weights: bool = False
    simdgroup_matvec: bool = False
    simdgroup_matmul: bool = False
    bounded_kv_capacity: bool = False
    fast_rms_norm: bool = False
    fast_rope: bool = False
    fast_swiglu: bool = False
    tiled_prefill_attention: bool = False


WEEK2_CHECKPOINT_FEATURES = {
    "kv-cache": Week2CheckpointFeatures(),
    "packed-weights": Week2CheckpointFeatures(quantized_weights=True),
    "quantized-matvec": Week2CheckpointFeatures(quantized_weights=True, simdgroup_matvec=True),
    "simd-matmul": Week2CheckpointFeatures(
        quantized_weights=True, simdgroup_matvec=True, simdgroup_matmul=True
    ),
    "rmsnorm": Week2CheckpointFeatures(
        quantized_weights=True, simdgroup_matvec=True, simdgroup_matmul=True, fast_rms_norm=True
    ),
    "rope": Week2CheckpointFeatures(
        quantized_weights=True, simdgroup_matvec=True, simdgroup_matmul=True, fast_rms_norm=True, fast_rope=True
    ),
    "swiglu": Week2CheckpointFeatures(
        quantized_weights=True, simdgroup_matvec=True, simdgroup_matmul=True,
        fast_rms_norm=True, fast_rope=True, fast_swiglu=True,
    ),
}
WEEK2_CHECKPOINT_FEATURES["tiled-prefill"] = replace(
    WEEK2_CHECKPOINT_FEATURES["swiglu"], tiled_prefill_attention=True
)
WEEK2_CHECKPOINTS = tuple(WEEK2_CHECKPOINT_FEATURES)


ProjectionWeight = mx.array | QuantizedWeights


def _project(x: mx.array, weight: ProjectionWeight) -> mx.array:
    return quantized_linear(x, weight) if isinstance(weight, QuantizedWeights) else linear(x, weight)


class Qwen3MultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        wq: ProjectionWeight,
        wk: ProjectionWeight,
        wv: ProjectionWeight,
        wo: ProjectionWeight,
        q_norm: mx.array,
        k_norm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        rms_norm_eps: float = 1e-5,
        use_flash_attention: bool = False,
        norm_cls=RMSNorm,
        rope_cls=RoPE,
        use_tiled_prefill_attention: bool = False,
    ):
        self.hidden_size=hidden_size
        self.num_heads=num_heads
        self.num_kv_heads=num_kv_heads
        self.head_dim=head_dim
        self.scale = head_dim**-0.5
# 768 -> vocab_size
        self.wq=wq
        self.wk=wk
        self.wv=wv
        self.wo=wo

        self.q_norm = norm_cls(head_dim, q_norm, eps=rms_norm_eps)
        self.k_norm = norm_cls(head_dim, k_norm, eps=rms_norm_eps)

        self.rope = rope_cls(head_dim, max_seq_len, theta, traditional=False)
        self.use_flash_attention=use_flash_attention
        self.use_tiled_prefill_attention = use_tiled_prefill_attention
        self.attention_dispatch_counts = {
            "tiled_prefill": 0,
            "tiled_prefill_fallback": 0,
            "readable": 0,
        }

    def __call__(
        self,
        x: mx.array,
        offsets: int | list[int] | mx.array,
        cache: TinyKvCache,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        B,L,_=x.shape

        q=_project(x,self.wq).reshape(B,L,self.num_heads,self.head_dim)
        k=_project(x,self.wk).reshape(B,L,self.num_kv_heads,self.head_dim)
        v=_project(x,self.wv).reshape(B,L,self.num_kv_heads,self.head_dim)

        q=self.q_norm(q)
        k=self.k_norm(k)

        if isinstance(self.rope, RoPE):
            if isinstance(offsets, int):
                offsets = slice(offsets, offsets + L)
            else:
                offsets = [slice(i, i + L) for i in offsets]

        q=self.rope(q,offsets)
        k=self.rope(k,offsets)

        q=q.transpose(0,2,1,3)
        k=k.transpose(0,2,1,3)
        v=v.transpose(0,2,1,3)

        k, v, _, mask = cache.update_and_fetch(k, v, mask_length=L, mask=mask)

        # Route on the new query length, not the number of cached keys.
        if (
            self.use_tiled_prefill_attention
            and L >= DENSE_PREFILL_MIN_QUERY
            and self.head_dim == 128
            and q.dtype == k.dtype == v.dtype == mx.bfloat16
        ):
            out = dense_prefill_attention_mma(q, k, v, scale=self.scale, mask=mask)
            self.attention_dispatch_counts["tiled_prefill"] += 1
        else:
            out = scaled_dot_product_attention_grouped(
                q.astype(mx.float32),
                k.astype(mx.float32),
                v.astype(mx.float32),
                scale=self.scale,
                mask=mask,
            )
            self.attention_dispatch_counts["readable"] += 1
            if self.use_tiled_prefill_attention:
                self.attention_dispatch_counts["tiled_prefill_fallback"] += 1
        out = out.astype(x.dtype)

        out=out.transpose(0,2,1,3).reshape(B,L,self.num_heads*self.head_dim)
        return _project(out,self.wo)


class Qwen3MLP:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        w_gate: ProjectionWeight,
        w_up: ProjectionWeight,
        w_down: ProjectionWeight,
        fast_swiglu: bool = False,
    ):
        self.dim=dim
        self.hidden_dim=hidden_dim
        self.w_gate=w_gate
        self.w_up=w_up
        self.w_down=w_down
        self.fast_swiglu = fast_swiglu

    def __call__(self, x: mx.array) -> mx.array:
        gate = _project(x, self.w_gate)
        up = _project(x, self.w_up)
        hidden = swiglu(gate, up) if self.fast_swiglu else silu(gate) * up
        return _project(hidden, self.w_down)


class Qwen3TransformerBlock:
    def __init__(
        self,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        wq: ProjectionWeight,
        wk: ProjectionWeight,
        wv: ProjectionWeight,
        wo: ProjectionWeight,
        q_norm: mx.array,
        k_norm: mx.array,
        w_gate: ProjectionWeight,
        w_up: ProjectionWeight,
        w_down: ProjectionWeight,
        w_input_layernorm: mx.array,
        w_post_attention_layernorm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        use_flash_attention: bool = False,
        norm_cls=RMSNorm,
        rope_cls=RoPE,
        fast_swiglu: bool = False,
        use_tiled_prefill_attention: bool = False,
    ):
        self.num_attention_heads=num_attention_heads
        self.hidden_size=hidden_size

        self.input_layernorm=norm_cls(
            hidden_size,
            w_input_layernorm,
            eps=rms_norm_eps,
        )

        self.post_attention_layernorm=norm_cls(
            hidden_size,
            w_post_attention_layernorm,
            eps=rms_norm_eps
        )

        self.self_attn=Qwen3MultiHeadAttention(
            hidden_size=hidden_size,
            num_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            wq=wq,
            wk=wk,
            wv=wv,
            wo=wo,
            q_norm=q_norm,
            k_norm=k_norm,
            max_seq_len=max_seq_len,
            theta=theta,
            rms_norm_eps=rms_norm_eps,
            use_flash_attention=use_flash_attention,
            norm_cls=norm_cls,
            rope_cls=rope_cls,
            use_tiled_prefill_attention=use_tiled_prefill_attention,
        )

        self.mlp = Qwen3MLP(
            dim=hidden_size,
            hidden_dim=intermediate_size,
            w_gate=w_gate,
            w_up=w_up,
            w_down=w_down,
            fast_swiglu=fast_swiglu,
        )

    def __call__(
        self,
        x: mx.array,
        offset: int | list[int] | mx.array,
        cache: TinyKvCache,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        r=self.self_attn(
            self.input_layernorm(x),
            offset,
            cache,
            mask=mask
        )
        h=x+r

        r=self.mlp(self.post_attention_layernorm(h))
        out=h+r

        return out


class Qwen3ModelWeek2:
    def __init__(
        self,
        mlx_model: Any,
        enable_flash_attn: bool = False,
        *,
        checkpoint: str | None = None,
        use_mlx_quantized_linear: bool = False,
    ):
        if checkpoint is None:
            # The batch model needs the finished Week 2 path with per-request RoPE.
            checkpoint = "tiled-prefill" if use_mlx_quantized_linear else "quantized-matvec"
        if checkpoint not in WEEK2_CHECKPOINT_FEATURES:
            raise ValueError(f"unknown Week 2 checkpoint {checkpoint!r}")
        self.checkpoint = checkpoint
        features = WEEK2_CHECKPOINT_FEATURES[checkpoint]
        norm_cls = FastRMSNorm if features.fast_rms_norm else RMSNorm
        self.fast_rope = features.fast_rope

        def model_weight(layer):
            if not features.quantized_weights:
                return dequantize_linear(layer).astype(mx.bfloat16)
            return QuantizedWeights.from_mlx_layer(
                layer,
                use_simdgroup_matvec=features.simdgroup_matvec,
                use_simdgroup_matmul=features.simdgroup_matmul,
                use_mlx_quantized_linear=use_mlx_quantized_linear,
            )

        self.num_hidden_layers = mlx_model.args.num_hidden_layers
        self.hidden_size=mlx_model.args.hidden_size
        self.vocab_size=mlx_model.args.vocab_size
        self.precision=mx.bfloat16

        embedding_type = QuantizedEmbedding if features.quantized_weights else Embedding
        self.embedding=embedding_type(
            vocab_size=self.vocab_size,
            embedding_dim=self.hidden_size,
            weight=model_weight(mlx_model.model.embed_tokens),
        )

        self.layers_inner=[]

        for i in range(mlx_model.args.num_hidden_layers):
            layer = Qwen3TransformerBlock(
                num_attention_heads=mlx_model.args.num_attention_heads,
                num_kv_heads=mlx_model.args.num_key_value_heads,
                hidden_size=mlx_model.args.hidden_size,
                head_dim=mlx_model.args.head_dim,
                intermediate_size=mlx_model.args.intermediate_size,
                rms_norm_eps=mlx_model.args.rms_norm_eps,
                wq=model_weight(mlx_model.model.layers[i].self_attn.q_proj),
                wk=model_weight(mlx_model.model.layers[i].self_attn.k_proj),
                wv=model_weight(mlx_model.model.layers[i].self_attn.v_proj),
                wo=model_weight(mlx_model.model.layers[i].self_attn.o_proj),
                q_norm=mlx_model.model.layers[i].self_attn.q_norm.weight,
                k_norm=mlx_model.model.layers[i].self_attn.k_norm.weight,
                w_gate=model_weight(mlx_model.model.layers[i].mlp.gate_proj),
                w_up=model_weight(mlx_model.model.layers[i].mlp.up_proj),
                w_down=model_weight(mlx_model.model.layers[i].mlp.down_proj),
                w_input_layernorm=mlx_model.model.layers[i].input_layernorm.weight,
                w_post_attention_layernorm=mlx_model.model.layers[
                    i
                ].post_attention_layernorm.weight,
                max_seq_len=mlx_model.args.max_position_embeddings,
                theta=mlx_model.args.rope_theta,
                use_flash_attention=enable_flash_attn,
                norm_cls=norm_cls,
                rope_cls=FastRoPE if self.fast_rope else RoPE,
                fast_swiglu=features.fast_swiglu,
                use_tiled_prefill_attention=features.tiled_prefill_attention,
            )

            self.layers_inner.append(layer)

        self.norm=norm_cls(
            self.hidden_size,
            weight=mlx_model.model.norm.weight,
            eps=mlx_model.args.rms_norm_eps ,
        )

        if mlx_model.args.tie_word_embeddings:
            self.w_lm_head=None
        else:
            self.w_lm_head=model_weight(mlx_model.lm_head)

        self.mlx_model=mlx_model

    def create_kv_cache(self, capacity: int | None = None) -> list[TinyKvCache]:
        return [
            TinyKvFullCache(capacity=capacity) for _ in range(self.num_hidden_layers)
        ]

    def __call__(
        self,
        inputs: mx.array,
        offset: int | list[int] | mx.array,
        cache: list[TinyKvCache],
        *, logits_to_keep: int | None = None,
    ) -> mx.array:
        if logits_to_keep is not None and logits_to_keep <= 0:
            raise ValueError("logits_to_keep must be positive")
        if len(cache) != self.num_hidden_layers:
            raise ValueError(f"expected {self.num_hidden_layers} per-layer caches")
        if isinstance(offset, int):
            for layer_index, layer_cache in enumerate(cache):
                if layer_cache.offset != offset:
                    raise ValueError(
                        f"layer {layer_index} cache offset {layer_cache.offset} "
                        f"does not match model offset {offset}"
                    )

        h=self.embedding(inputs)

        mask="causal" if inputs.shape[-1]>1 else None

        if self.fast_rope:
            offset = FastRoPE.prepare_offsets(offset, inputs.shape[0])

        for layer,layer_cache in zip(self.layers_inner,cache):
            h=layer(h,offset,layer_cache,mask=mask)

        if logits_to_keep is not None:
            h = h[:, -logits_to_keep:, :]
        h=self.norm(h)

        if self.w_lm_head is not None:
            return _project(h,self.w_lm_head)

        return self.embedding.as_linear(h)
