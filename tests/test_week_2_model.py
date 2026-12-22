"""用两层微型 Qwen3 验证缓存、位置编码和模型输出的完整连接。"""

from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.qwen3 import Model, ModelArgs

from tiny_llm.attention import causal_mask
from tiny_llm.kv_cache import BatchingKvCache
from tiny_llm.models import dispatch_week3_batch_model
from tiny_llm.qwen3_week2 import Qwen3ModelWeek2
from extensions import tiny_llm_ext


def tiny_reference(*, tied=True, seed=7, head_dim=32):
    mx.random.seed(seed)
    args = ModelArgs(
        model_type="qwen3",
        hidden_size=4 * head_dim,
        num_hidden_layers=2,
        intermediate_size=8 * head_dim,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        vocab_size=32,
        max_position_embeddings=64,
        rope_theta=1000000,
        tie_word_embeddings=tied,
    )
    reference = Model(args)
    reference.set_dtype(mx.bfloat16)
    nn.quantize(reference, group_size=128, bits=4)
    mx.eval(reference.parameters())
    return reference


@pytest.fixture
def models():
    reference = tiny_reference()
    return Qwen3ModelWeek2(reference), reference


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("checkpoint", ["packed-weights", "quantized-matvec", "simd-matmul"])
def test_checkpoint_routes_all_projections_and_matches_mlx(tied, checkpoint):
    reference = tiny_reference(tied=tied)
    model = Qwen3ModelWeek2(reference, checkpoint=checkpoint)
    control = Qwen3ModelWeek2(reference, checkpoint=checkpoint, use_mlx_quantized_linear=True)
    cache, control_cache = (m.create_kv_cache(capacity=18) for m in (model, control))
    for length, offset in [(8, 0), (9, 8), (1, 17)]:
        tokens = mx.arange(offset, offset + length, dtype=mx.int32)[None, :]
        with patch.object(tiny_llm_ext, "quantized_matmul", wraps=tiny_llm_ext.quantized_matmul) as op:
            actual = model(tokens, offset, cache)
            mx.eval(actual)
            # Q/K/V/O and three MLP projections per layer, plus the vocabulary head.
            assert op.call_count == 7 * reference.args.num_hidden_layers + 1
            for call in op.call_args_list:
                assert call.args[4].shape[0] == length
                expected_simd = checkpoint == "simd-matmul" or (checkpoint == "quantized-matvec" and length <= 8)
                assert call.kwargs["use_simd"] is expected_simd
            op.reset_mock()
            expected = control(tokens, offset, control_cache)
            mx.eval(expected)
            op.assert_not_called()
        assert actual.dtype == expected.dtype == mx.bfloat16
        assert actual.shape == expected.shape == (1, length, reference.args.vocab_size)
        assert mx.allclose(actual, expected, rtol=0.05, atol=0.05).item()
        assert all(c.offset == offset + length for c in cache)


@pytest.mark.parametrize("tied", [True, False])
def test_week3_batch_model_keeps_week2_packed_projections(tied):
    reference = tiny_reference(tied=tied)
    model = dispatch_week3_batch_model("qwen3-0.6b", reference)
    assert model.checkpoint == "tiled-prefill"
    assert Qwen3ModelWeek2(reference).checkpoint == model.checkpoint

    # Slot 0 has a prefix, slot 1 is idle, and slot 2 just joined.
    caches = [BatchingKvCache(3) for _ in model.layers_inner]
    first = model.create_kv_cache()
    model(mx.array([[1, 2]]), 0, first)
    for batch, left, right in zip(caches, first, model.create_kv_cache()):
        batch.add_request(left, 0)
        batch.add_request(right, 2)

    with (
        patch.object(mx, "quantized_matmul", side_effect=AssertionError("unexpected MLX projection")),
        patch.object(tiny_llm_ext, "quantized_matmul", wraps=tiny_llm_ext.quantized_matmul) as packed_op,
        patch.object(tiny_llm_ext, "rope", wraps=tiny_llm_ext.rope) as rope,
    ):
        actual = model(mx.array([[3], [0], [7]]), [2, 0, 0], caches)
        mx.eval(actual)
    assert packed_op.call_count == 7 * model.num_hidden_layers + 1
    assert rope.call_count == 2 * model.num_hidden_layers
    for slot, ids in [(0, [1, 2, 3]), (2, [7])]:
        expected = model(mx.array([ids]), 0, model.create_kv_cache(), logits_to_keep=1)
        assert mx.allclose(actual[slot], expected[0], atol=0.05, rtol=0.05).item()


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_week3_rectangular_mask_keeps_prefix_and_blocks_future_tokens(dtype):
    # Five cached tokens followed by three queries at absolute positions 5, 6, 7.
    mask = causal_mask(L=3, S=8, dtype=dtype)
    expected = mx.array([
        [0, 0, 0, 0, 0, 0, -mx.inf, -mx.inf],
        [0, 0, 0, 0, 0, 0,       0, -mx.inf],
        [0, 0, 0, 0, 0, 0,       0,       0],
    ], dtype=dtype)
    assert mask.dtype == dtype
    assert mx.array_equal(mask, expected).item()


def test_week3_rectangular_mask_rejects_missing_keys():
    with pytest.raises(ValueError, match="S >= L"):
        causal_mask(L=3, S=2, dtype=mx.float32)


@pytest.mark.parametrize("chunks", [(5, 3), (5, 1), (9, 9, 3)])
def test_week3_chunked_prefill_matches_one_shot_logits_at_every_position(chunks):
    # The second 9-token chunk uses tiled attention with a nonempty KV prefix.
    model = dispatch_week3_batch_model("qwen3-0.6b", tiny_reference(head_dim=128))
    tokens = mx.arange(sum(chunks), dtype=mx.int32)[None, :]
    full = model(tokens, [0], model.create_kv_cache())
    cache = model.create_kv_cache()
    start = 0
    for length in chunks:
        end = start + length
        logits = model(tokens[:, start:end], [start], cache)
        assert all(layer.offset == end for layer in cache)
        assert logits.shape == full[:, start:end].shape
        assert mx.allclose(logits, full[:, start:end], atol=0.05, rtol=0.05).item()
        start = end


def test_unknown_checkpoint_rejected():
    with pytest.raises(ValueError, match="unknown Week 2 checkpoint"):
        Qwen3ModelWeek2(None, checkpoint="typo")


def test_rmsnorm_checkpoint_replaces_every_norm_only_on_request():
    from tiny_llm import FastRMSNorm, RMSNorm

    reference = tiny_reference()
    control = Qwen3ModelWeek2(reference, checkpoint="simd-matmul")
    fused = Qwen3ModelWeek2(reference, checkpoint="rmsnorm")

    def norms(model):
        for block in model.layers_inner:
            yield from (block.input_layernorm, block.self_attn.q_norm, block.self_attn.k_norm,
                        block.post_attention_layernorm)
        yield model.norm

    assert all(type(n) is RMSNorm for n in norms(control))
    assert all(type(n) is FastRMSNorm for n in norms(fused))
    cache, control_cache = fused.create_kv_cache(), control.create_kv_cache()
    for step, (length, offset) in enumerate(((10, 0), (1, 10)), start=1):
        tokens = mx.arange(offset, offset + length)[None, :]
        actual = fused(tokens, offset, cache, logits_to_keep=1)
        expected = control(tokens, offset, control_cache, logits_to_keep=1)
        assert mx.allclose(actual, expected, atol=0.05, rtol=0.05).item()
        assert all(n.dispatch_counts["register_cached"] == step for n in norms(fused))


def test_rope_checkpoint_reuses_one_offset_vector_for_every_q_and_k():
    from tiny_llm import FastRMSNorm, FastRoPE, RoPE

    reference = tiny_reference()
    control = Qwen3ModelWeek2(reference, checkpoint="rmsnorm")
    fused = Qwen3ModelWeek2(reference, checkpoint="rope")
    assert all(isinstance(b.self_attn.rope, RoPE) for b in control.layers_inner)
    assert all(isinstance(b.self_attn.rope, FastRoPE) for b in fused.layers_inner)
    assert all(isinstance(b.self_attn.q_norm, FastRMSNorm) for b in fused.layers_inner)
    cache, control_cache = fused.create_kv_cache(), control.create_kv_cache()
    for length, offset in [(10, 0), (1, 10)]:
        tokens = mx.arange(offset, offset + length)[None, :]
        expected = control(tokens, offset, control_cache)
        with patch.object(tiny_llm_ext, "rope", wraps=tiny_llm_ext.rope) as op:
            actual = fused(tokens, offset, cache)
            assert mx.allclose(actual, expected, atol=0.05, rtol=0.05).item()
        assert [call.args[0].shape[2] for call in op.call_args_list] == [4, 2] * len(cache)
        positions = op.call_args_list[0].args[1]
        assert positions.dtype == mx.int32 and positions.tolist() == [offset]
        assert all(call.args[1] is positions for call in op.call_args_list)
        assert all(layer.offset == offset + length for layer in cache)


def test_swiglu_checkpoint_fuses_each_mlp_only_when_selected():
    from tiny_llm import FastRMSNorm, FastRoPE

    reference = tiny_reference()
    control = Qwen3ModelWeek2(reference, checkpoint="rope")
    fused = Qwen3ModelWeek2(reference, checkpoint="swiglu")
    assert all(isinstance(b.self_attn.rope, FastRoPE) for b in fused.layers_inner)
    assert all(isinstance(b.post_attention_layernorm, FastRMSNorm) for b in fused.layers_inner)
    cache, control_cache = fused.create_kv_cache(), control.create_kv_cache()
    for length, offset in [(10, 0), (1, 10)]:
        tokens = mx.arange(offset, offset + length)[None, :]
        with patch.object(tiny_llm_ext, "swiglu", wraps=tiny_llm_ext.swiglu) as op:
            expected = control(tokens, offset, control_cache)
            op.assert_not_called()
            actual = fused(tokens, offset, cache)
            assert op.call_count == len(cache)
            for call in op.call_args_list:
                gate, up = call.args
                assert gate.shape == up.shape == (1, length, reference.args.intermediate_size)
                assert gate.dtype == up.dtype == mx.bfloat16
        assert mx.allclose(actual, expected, atol=0.05, rtol=0.05).item()
        assert all(layer.offset == offset + length for layer in cache)


def test_tiled_prefill_checkpoint_routes_each_layer_and_keeps_cached_decode():
    reference = tiny_reference(head_dim=128)
    control = Qwen3ModelWeek2(reference, checkpoint="swiglu")
    tiled = Qwen3ModelWeek2(reference, checkpoint="tiled-prefill")
    cache = tiled.create_kv_cache(capacity=14)
    control_cache = control.create_kv_cache(capacity=14)
    native = tiny_llm_ext._ext
    # Short prefix, eligible prefill with cached keys, then one-token decode.
    for offset, length, expected_calls in [(0, 3, 0), (3, 10, len(cache)), (13, 1, 0)]:
        tokens = mx.arange(offset, offset + length, dtype=mx.int32)[None, :]
        with patch.object(native, "_dense_attention_prefill_mma", wraps=native._dense_attention_prefill_mma) as op:
            expected = control(tokens, offset, control_cache)
            op.assert_not_called()
            actual = tiled(tokens, offset, cache)
            mx.eval(actual, expected)
            assert op.call_count == expected_calls
        assert actual.shape == expected.shape == (1, length, reference.args.vocab_size)
        assert actual.dtype == expected.dtype == mx.bfloat16
        assert mx.allclose(actual, expected, atol=0.05, rtol=0.05).item()
        assert all(entry.offset == offset + length for entry in cache)
    for block in tiled.layers_inner:
        assert block.self_attn.attention_dispatch_counts == {
            "tiled_prefill": 1, "tiled_prefill_fallback": 2, "readable": 2,
        }


@pytest.mark.parametrize("seed", [0, 4])
def test_day5_cumulative_routes_and_logits(seed):
    reference = tiny_reference(seed=seed)
    layers = reference.args.num_hidden_layers
    # Four norms and two rotary calls per layer, plus one final norm per forward.
    norms = 4 * layers + 1
    routes = {
        "simd-matmul": (0, 0, 0),
        "rmsnorm": (norms, 0, 0),
        "rope": (norms, 2 * layers, 0),
        "swiglu": (norms, 2 * layers, layers),
    }
    previous = {}
    for checkpoint, expected_calls in routes.items():
        model = Qwen3ModelWeek2(reference, checkpoint=checkpoint)
        cache = model.create_kv_cache(capacity=11)
        for offset, length in ((0, 10), (10, 1)):
            tokens = mx.arange(offset + 1, offset + length + 1, dtype=mx.int32)[None, :]
            with (
                patch.object(tiny_llm_ext, "quantized_matmul", wraps=tiny_llm_ext.quantized_matmul) as proj,
                patch.object(tiny_llm_ext, "rms_norm", wraps=tiny_llm_ext.rms_norm) as norm,
                patch.object(tiny_llm_ext, "rope", wraps=tiny_llm_ext.rope) as rope,
                patch.object(tiny_llm_ext, "swiglu", wraps=tiny_llm_ext.swiglu) as swiglu,
            ):
                logits = model(tokens, offset, cache)
                mx.eval(logits)
                assert proj.call_count == 7 * layers + 1
                assert all(call.kwargs["use_simd"] for call in proj.call_args_list), checkpoint
                assert (norm.call_count, rope.call_count, swiglu.call_count) == expected_calls, checkpoint
            assert logits.shape == (1, length, reference.args.vocab_size)
            assert logits.dtype == mx.bfloat16
            assert all(c.offset == offset + length for c in cache)
            if offset in previous:
                assert mx.allclose(logits, previous[offset], atol=0.05, rtol=0.05).item(), checkpoint
            previous[offset] = logits


@pytest.mark.parametrize("checkpoint", ["kv-cache", "quantized-matvec", "simd-matmul"])
def test_last_logits_keep_same_cache_and_last_row(checkpoint):
    model = Qwen3ModelWeek2(tiny_reference(), checkpoint=checkpoint)
    ids = mx.arange(10, dtype=mx.int32)[None, :]
    cache = model.create_kv_cache()
    last = model(ids, 0, cache, logits_to_keep=1)
    full = model(ids, 0, model.create_kv_cache())
    assert last.shape == (1, 1, model.vocab_size)
    assert all(layer.offset == 10 for layer in cache)
    assert mx.allclose(last, full[:, -1:], atol=0.05, rtol=0.05).item()


@pytest.mark.parametrize("capacity", [None, 7], ids=["concat", "bounded"])
def test_cache_factory_isolates_layers_and_requests(models, capacity):
    model, _ = models
    first = model.create_kv_cache(capacity=capacity)
    second = model.create_kv_cache(capacity=capacity)
    assert len(first) == len(second) == 2
    assert len({id(cache) for cache in first + second}) == 4
    assert all(entry.capacity == capacity for entry in first + second)

    key = mx.zeros((1, 2, 3, 32), dtype=mx.bfloat16)
    first[0].update_and_fetch(key, key)
    assert [cache.offset for cache in first] == [3, 0]
    assert [cache.offset for cache in second] == [0, 0]


@pytest.mark.parametrize("chunk_lengths", [(6,), (1, 1, 1, 1, 1, 1), (3, 1, 2)])
@pytest.mark.parametrize("capacity", [None, 8], ids=["concat", "bounded"])
def test_cached_model_matches_full_sequence(models, chunk_lengths, capacity):
    model, reference = models
    tokens = mx.array([[1, 4, 2, 5, 3, 6]], dtype=mx.int32)
    expected = reference(tokens)
    cache = model.create_kv_cache(capacity=capacity)
    outputs = []
    offset = 0
    for length in chunk_lengths:
        outputs.append(model(tokens[:, offset : offset + length], offset, cache))
        offset += length
        assert [entry.offset for entry in cache] == [offset, offset]
        if capacity is not None:
            assert all(entry.key_values[0].shape[2] == capacity for entry in cache)
            assert all(entry.logical_copy_bytes == 0 for entry in cache)

    actual = mx.concatenate(outputs, axis=1)
    assert actual.shape == expected.shape == (1, 6, 32)
    assert actual.dtype == mx.bfloat16
    np.testing.assert_allclose(
        np.array(actual.astype(mx.float32)),
        np.array(expected.astype(mx.float32)),
        rtol=0.05,
        atol=0.05,
    )


def test_wrong_offset_is_rejected_before_any_layer_changes(models):
    model, _ = models
    cache = model.create_kv_cache()
    key = mx.zeros((1, 2, 1, 32), dtype=mx.bfloat16)
    cache[1].update_and_fetch(key, key)
    with pytest.raises(ValueError, match="layer 1 cache offset"):
        model(mx.array([[1]], dtype=mx.int32), 0, cache)
    assert cache[0].key_values is None
    assert [entry.offset for entry in cache] == [0, 1]


def test_incomplete_cache_list_is_rejected(models):
    model, _ = models
    with pytest.raises(ValueError, match="expected 2 per-layer caches"):
        model(mx.array([[1]], dtype=mx.int32), 0, model.create_kv_cache()[:1])


def test_model_capacity_overflow_preserves_all_layer_caches(models):
    model, _ = models
    cache = model.create_kv_cache(capacity=3)
    mx.eval(model(mx.array([[1, 2, 3]], dtype=mx.int32), 0, cache))
    previous = [(entry.key_values, entry.slice_write_bytes) for entry in cache]

    with pytest.raises(ValueError, match="capacity 3 exceeded"):
        model(mx.array([[4]], dtype=mx.int32), 3, cache)

    for entry, (storage, writes) in zip(cache, previous):
        assert entry.offset == 3
        assert entry.key_values is storage
        assert entry.slice_write_bytes == writes
        assert entry.logical_copy_bytes == 0
