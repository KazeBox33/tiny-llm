"""Exercise the packed and paged path not covered by the dense Day 6 fixture."""

import mlx.core as mx
import pytest
from mlx import nn
from mlx_lm.models.qwen3_moe import Model, ModelArgs

from tiny_llm.models import dispatch_model
from tiny_llm.moe import Moe, route_topk
from tiny_llm.quantize import QuantizedWeights
from tiny_llm.qwen3_week3 import Qwen3MLP


@pytest.mark.parametrize("top_k", [1, 4])
def test_router_extremes(top_k):
    mx.random.seed(42)
    router = nn.Linear(128, 4, bias=False)
    router.set_dtype(mx.bfloat16)
    weights = QuantizedWeights.from_mlx_layer(
        router.to_quantized(group_size=128, bits=4)
    )
    x = mx.random.normal((2, 3, 128), dtype=mx.bfloat16)
    probs, ids, scores = route_topk(x, weights, top_k, norm_topk_prob=True)
    expected = mx.argsort(probs, axis=-1)[..., -top_k:]
    assert mx.array_equal(mx.sort(ids), mx.sort(expected)).item()
    assert mx.allclose(scores.sum(axis=-1), mx.ones((2, 3)), atol=0.01).item()


def test_fp16_moe_paged_prefill_then_decode():
    mx.random.seed(6)
    args = ModelArgs(
        model_type="qwen3_moe",
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        num_attention_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[0],
        moe_intermediate_size=128,
        rms_norm_eps=1e-6,
        vocab_size=128,
        num_key_value_heads=1,
        head_dim=128,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        max_position_embeddings=256,
        norm_topk_prob=True,
    )
    reference = Model(args)
    reference.set_dtype(mx.float16)
    nn.quantize(reference, group_size=128, bits=4)
    model = dispatch_model("qwen3-30b-a3b", reference, week=3, page_size=8)
    assert isinstance(model.layers_inner[0].mlp, Qwen3MLP)
    assert isinstance(model.layers_inner[1].mlp, Moe)
    assert reference.model.embed_tokens.scales.dtype == mx.float16
    assert model.embedding.weight.weight is reference.model.embed_tokens.weight

    cache = model.create_kv_cache()
    tokens = mx.arange(18, dtype=mx.int32)[None, :]
    # A full second page, then two single-token steps on a new page.
    for start, end in [(0, 16), (16, 17), (17, 18)]:
        logits = model(tokens[:, start:end], start, cache, logits_to_keep=1)
        expected = reference(tokens[:, :end])[:, -1:, :]
        assert logits.shape == expected.shape == (1, 1, 128)
        assert all(layer.offset == end for layer in cache)
        actual_probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        expected_probs = mx.softmax(expected.astype(mx.float32), axis=-1)
        assert mx.allclose(actual_probs, expected_probs, rtol=0.05, atol=0.002).item()
