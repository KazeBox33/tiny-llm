"""Track full-prompt calls, per-layer offsets, and slot reuse without model files."""

import mlx.core as mx
import pytest

from tiny_llm.batch import batch_generate
from tiny_llm.kv_cache import BatchingKvCache, TinyKvFullCache


class DigitDecoder:
    def __init__(self, tokenizer):
        self.text = ""

    def add_token(self, token):
        self.text += str(token)


class DigitTokenizer:
    eos_token_id = 9
    _tokenizer = None
    detokenizer = DigitDecoder(None)

    def encode(self, prompt, add_special_tokens):
        return [int(c) for c in prompt]


class CountingModel:
    """Each token predicts the next digit, ending at 9."""

    num_hidden_layers = 2

    def __init__(self):
        self.prefills = []
        self.steps = []
        self.allocated = []

    def create_kv_cache(self):
        layers = [TinyKvFullCache() for _ in range(self.num_hidden_layers)]
        self.allocated.extend(layers)
        return layers

    def __call__(self, inputs, offsets, cache, *, logits_to_keep):
        assert logits_to_keep == 1
        if isinstance(cache[0], BatchingKvCache):
            assert inputs.shape == (len(offsets), 1)
            self.steps.append((inputs[:, 0].tolist(), offsets))
            for layer in cache:
                assert [c.offset if c else 0 for c in layer.slots] == offsets
        else:
            self.prefills.append(inputs[0].tolist())

        kv = inputs[:, None, :, None].astype(mx.float32)
        for layer in cache:
            layer.update_and_fetch(kv, kv)
        return (mx.arange(10) == inputs[:, -1:, None] + 1).astype(mx.float32)


def test_requests_keep_their_offsets_as_neighbors_leave_and_join():
    model = CountingModel()
    prompts = ["12", "7", "6"]
    result = batch_generate(
        model, DigitTokenizer(), prompts, batch_size=2, prefill_step=1
    )
    assert prompts == ["12", "7", "6"]
    assert result == [(1, "8"), (2, "78"), (0, "345678")]
    assert model.prefills == [[1, 2], [7], [6]]
    assert model.steps[:3] == [
        ([3, 0], [2, 0]),  # idle slot
        ([4, 8], [3, 1]),  # second request finishes
        ([5, 7], [4, 1]),  # third request reuses the slot
    ]
    assert all(c.offset == 0 and c.key_values is None for c in model.allocated)


def test_pending_request_prefills_once_even_when_queue_is_empty():
    model = CountingModel()
    result = batch_generate(model, DigitTokenizer(), ["34", "7"], batch_size=1)
    assert model.prefills == [[3, 4], [7]]
    assert result == [(0, "5678"), (1, "8")]


@pytest.mark.parametrize(
    "prompt, expected, steps",
    [("8", "", 0), ("123", "", 0), ("12", "3", 0), ("1", "23", 1)],
)
def test_stop_at_eos_or_total_length(prompt, expected, steps):
    model = CountingModel()
    result = batch_generate(model, DigitTokenizer(), [prompt], max_seq_len=3)
    assert result == [(0, expected)]
    assert len(model.steps) == steps
    assert all(c.key_values is None for c in model.allocated)


def test_reject_oversized_prompt_before_allocating_request_cache():
    model = CountingModel()
    with pytest.raises(ValueError, match="max_seq_len"):
        batch_generate(model, DigitTokenizer(), ["123"], max_seq_len=2)
    assert not model.allocated and not model.prefills
