from typing import Any

import mlx.core as mx

from .attention import paged_attention, scaled_dot_product_attention_grouped
from .embedding import QuantizedEmbedding
from .kv_cache import BatchingKvCache, TinyKvCache
from .moe import Moe
from .paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool
from .quantize import QuantizedWeights
from .qwen3_week2 import ProjectionWeight, _project
from .week2_kernels import FastRMSNorm, FastRoPE, swiglu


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
        use_paged_attention: bool = True,
    ):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.wq, self.wk, self.wv, self.wo = wq, wk, wv, wo
        self.q_norm = FastRMSNorm(head_dim, q_norm, eps=rms_norm_eps)
        self.k_norm = FastRMSNorm(head_dim, k_norm, eps=rms_norm_eps)
        self.rope = FastRoPE(head_dim, max_seq_len, theta, traditional=False)
        self.use_paged_attention = use_paged_attention

    def __call__(
        self,
        x: mx.array,
        offsets: int | list[int] | mx.array,
        cache: TinyKvCache,
        mask: mx.array | str | None = None,
        layouts: dict | None = None,
    ) -> mx.array:
        batch, length, _ = x.shape
        q = _project(x, self.wq).reshape(batch, length, self.num_heads, self.head_dim)
        k = _project(x, self.wk).reshape(
            batch, length, self.num_kv_heads, self.head_dim
        )
        v = _project(x, self.wv).reshape(
            batch, length, self.num_kv_heads, self.head_dim
        )

        q = self.q_norm(q)
        k = self.k_norm(k)
        q = self.rope(q, offsets)
        k = self.rope(k, offsets)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        if self.use_paged_attention:
            if not hasattr(cache, "update_and_fetch_paged"):
                raise TypeError("paged attention requires a paged KV cache")
            if isinstance(cache, BatchingKvCache):
                metadata = cache.update_and_fetch_paged(
                    k, v, mask_length=length, mask=mask, layouts=layouts
                )
            else:
                metadata = cache.update_and_fetch_paged(k, v, mask_length=length, mask=mask)
            out = paged_attention(
                q,
                metadata.key_pages,
                metadata.value_pages,
                metadata.block_table,
                metadata.context_lens,
                metadata.page_size,
                scale=self.scale,
                mask=metadata.mask,
            ).astype(x.dtype)
        else:
            k, v, _, mask = cache.update_and_fetch(k, v, mask_length=length, mask=mask)
            out = scaled_dot_product_attention_grouped(
                q.astype(mx.float32),
                k.astype(mx.float32),
                v.astype(mx.float32),
                scale=self.scale,
                mask=mask,
            ).astype(x.dtype)
        out = out.transpose(0, 2, 1, 3).reshape(
            batch, length, self.num_heads * self.head_dim
        )
        return _project(out, self.wo)


class Qwen3MLP:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        w_gate: ProjectionWeight,
        w_up: ProjectionWeight,
        w_down: ProjectionWeight,
    ):
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down

    def __call__(self, x: mx.array) -> mx.array:
        gate = _project(x, self.w_gate)
        up = _project(x, self.w_up)
        return _project(swiglu(gate, up), self.w_down)


class Qwen3TransformerBlock:
    def __init__(
        self,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        rms_norm_eps: float,
        wq: ProjectionWeight,
        wk: ProjectionWeight,
        wv: ProjectionWeight,
        wo: ProjectionWeight,
        q_norm: mx.array,
        k_norm: mx.array,
        w_input_layernorm: mx.array,
        w_post_attention_layernorm: mx.array,
        mlp: Qwen3MLP | Moe,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        use_paged_attention: bool = True,
    ):
        self.input_layernorm = FastRMSNorm(hidden_size, w_input_layernorm, eps=rms_norm_eps)
        self.self_attn = Qwen3MultiHeadAttention(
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
            use_paged_attention=use_paged_attention,
        )
        self.post_attention_layernorm = FastRMSNorm(
            hidden_size, w_post_attention_layernorm, eps=rms_norm_eps
        )
        self.mlp = mlp

    def __call__(
        self,
        x: mx.array,
        offset: int | list[int] | mx.array,
        cache: TinyKvCache,
        mask: mx.array | str | None = None,
        layouts: dict | None = None,
    ) -> mx.array:
        h = x + self.self_attn(
            self.input_layernorm(x), offset, cache, mask=mask, layouts=layouts
        )
        return h + self.mlp(self.post_attention_layernorm(h))


def is_qwen3_moe_sparse_layer(args: Any, layer_idx: int) -> bool:
    return (
        getattr(args, "num_experts", 0) > 0
        and layer_idx not in getattr(args, "mlp_only_layers", [])
        and (layer_idx + 1) % getattr(args, "decoder_sparse_step", 1) == 0
    )


class Qwen3ModelWeek3:
    def __init__(
        self,
        mlx_model: Any,
        page_size: int = 128,
        enable_paged_attention: bool = True,
        use_mlx_quantized_linear: bool = False,
    ):
        args = mlx_model.args
        self.num_hidden_layers = args.num_hidden_layers
        self.hidden_size = args.hidden_size
        self.vocab_size = args.vocab_size
        self.page_size = page_size
        self.enable_paged_attention = enable_paged_attention
        self.precision = mx.bfloat16
        self.mlx_model = mlx_model

        def model_weight(layer: Any) -> QuantizedWeights:
            weight = QuantizedWeights.from_mlx_layer(
                layer,
                use_simdgroup_matmul=True,
                use_mlx_quantized_linear=use_mlx_quantized_linear,
            )
            # The MoE checkpoint uses FP16 metadata; keep packed weights shared
            # and match the BF16 activations expected by the paged kernels.
            weight.scales = weight.scales.astype(self.precision)
            weight.biases = weight.biases.astype(self.precision)
            return weight

        self.page_pools = [
            TinyKvPagedPool(page_size=page_size) for _ in range(self.num_hidden_layers)
        ]
        self.embedding = QuantizedEmbedding(
            vocab_size=self.vocab_size,
            embedding_dim=self.hidden_size,
            weight=model_weight(mlx_model.model.embed_tokens),
            use_custom_kernel=True,
        )
        self.layers_inner = []
        for i in range(self.num_hidden_layers):
            source = mlx_model.model.layers[i]
            wq = model_weight(source.self_attn.q_proj)
            wk = model_weight(source.self_attn.k_proj)
            wv = model_weight(source.self_attn.v_proj)
            wo = model_weight(source.self_attn.o_proj)
            if is_qwen3_moe_sparse_layer(args, i):
                mlp = Moe(
                    w_router=model_weight(source.mlp.gate),
                    w_gate=model_weight(source.mlp.switch_mlp.gate_proj),
                    w_up=model_weight(source.mlp.switch_mlp.up_proj),
                    w_down=model_weight(source.mlp.switch_mlp.down_proj),
                    num_experts_per_tok=args.num_experts_per_tok,
                    norm_topk_prob=args.norm_topk_prob,
                )
            else:
                mlp = Qwen3MLP(
                    args.hidden_size,
                    args.intermediate_size,
                    model_weight(source.mlp.gate_proj),
                    model_weight(source.mlp.up_proj),
                    model_weight(source.mlp.down_proj),
                )
            self.layers_inner.append(
                Qwen3TransformerBlock(
                    num_attention_heads=args.num_attention_heads,
                    num_kv_heads=args.num_key_value_heads,
                    hidden_size=args.hidden_size,
                    head_dim=args.head_dim,
                    rms_norm_eps=args.rms_norm_eps,
                    wq=wq,
                    wk=wk,
                    wv=wv,
                    wo=wo,
                    q_norm=source.self_attn.q_norm.weight,
                    k_norm=source.self_attn.k_norm.weight,
                    w_input_layernorm=source.input_layernorm.weight,
                    w_post_attention_layernorm=source.post_attention_layernorm.weight,
                    mlp=mlp,
                    max_seq_len=args.max_position_embeddings,
                    theta=args.rope_theta,
                    use_paged_attention=enable_paged_attention,
                )
            )

        self.norm = FastRMSNorm(
            self.hidden_size,
            weight=mlx_model.model.norm.weight,
            eps=args.rms_norm_eps,
        )
        self.w_lm_head = (
            None if args.tie_word_embeddings else model_weight(mlx_model.lm_head)
        )

    def create_kv_cache(self) -> list[TinyKvCache]:
        return [TinyKvPagedCache(pool) for pool in self.page_pools]

    def __call__(
        self,
        inputs: mx.array,
        offset: int | list[int] | mx.array,
        cache: list[TinyKvCache],
        *,
        logits_to_keep: int | None = None,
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

        h = self.embedding(inputs)
        offset = FastRoPE.prepare_offsets(offset, inputs.shape[0])
        mask = "causal" if inputs.shape[-1] > 1 else None
        layouts = {}
        for layer, layer_cache in zip(self.layers_inner, cache, strict=True):
            h = layer(h, offset, layer_cache, mask=mask, layouts=layouts)

        if logits_to_keep is not None:
            h = h[:, -logits_to_keep:, :]
        h = self.norm(h)
        return (
            _project(h, self.w_lm_head)
            if self.w_lm_head is not None
            else self.embedding.as_linear(h)
        )
