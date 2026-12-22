"""Track prompt chunks, per-layer offsets, and slot reuse without model files."""

import mlx.core as mx
import pytest

from tiny_llm.batch import Request, batch_generate
from tiny_llm.kv_cache import BatchingKvCache, TinyKvFullCache
from tiny_llm.paged_kv_cache import TinyKvPagedCache
from tiny_llm.qwen3_week3 import Qwen3ModelWeek3
from .test_week_2_model import tiny_reference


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


class CountingCache(TinyKvFullCache):
    """Count every release call, even if the underlying cache is already empty."""

    def __init__(self):
        super().__init__()
        self.release_count = 0

    def release(self):
        self.release_count += 1
        super().release()


def test_paged_scheduler_reuses_slots_without_dense_gather(monkeypatch):
    model = Qwen3ModelWeek3(tiny_reference(head_dim=128), page_size=3)
    tokenizer = DigitTokenizer()
    tokenizer.eos_token_id = -1
    prompts = ["12", "34567", "8", "234", "1234567"]

    def forbid_gather(*args):
        pytest.fail("paged prefill/decode must never reconstruct dense K/V")

    monkeypatch.setattr(TinyKvPagedCache, "gather_dense", forbid_gather)
    results = batch_generate(model, tokenizer, prompts, max_seq_len=8, batch_size=2, prefill_step=2)
    assert sorted(idx for idx, _ in results) == list(range(len(prompts)))
    for pool in model.page_pools:
        assert pool.num_free_pages == pool.num_pages > 0
        assert pool.reused_page_allocations > 0

    # A request must produce the same tokens whether or not it has neighbors.
    for idx, text in results:
        single = batch_generate(model, tokenizer, [prompts[idx]], max_seq_len=8, batch_size=1, prefill_step=2)
        assert single == [(0, text)]


class CountingModel:
    """Each token predicts the next digit, ending at 9."""

    num_hidden_layers = 2

    def __init__(self):
        self.prefills = []
        self.steps = []
        self.allocated = []

    def create_kv_cache(self):
        layers = [CountingCache() for _ in range(self.num_hidden_layers)]
        self.allocated.extend(layers)
        return layers

    def assert_released_once(self):
        assert self.allocated
        for layer in self.allocated:
            assert layer.release_count == 1
            assert layer.offset == 0 and layer.key_values is None

    def __call__(self, inputs, offsets, cache, *, logits_to_keep):
        assert logits_to_keep == 1
        if isinstance(cache[0], BatchingKvCache):
            assert inputs.shape == (len(offsets), 1)
            self.steps.append((inputs[:, 0].tolist(), offsets))
            for layer in cache:
                assert [c.offset if c else 0 for c in layer.slots] == offsets
        else:
            assert offsets == [cache[0].offset]
            assert all(layer.offset == offsets[0] for layer in cache)
            self.prefills.append(inputs[0].tolist())

        kv = inputs[:, None, :, None].astype(mx.float32)
        for layer in cache:
            layer.update_and_fetch(kv, kv)
        return (mx.arange(10) == inputs[:, -1:, None] + 1).astype(mx.float32)


def test_only_the_last_chunk_starts_generation():
    model = CountingModel()
    req = Request(model, DigitTokenizer(), "18236", prefill_max_step=2)

    # The first chunk predicts EOS, but three prompt tokens still remain.
    for end in (2, 4):
        req.try_prefill()
        assert req.offset == end
        assert all(layer.offset == end for layer in req.kv_cache)
        assert not req.is_prefill_done and not req.is_done
        assert req.next_token is None and req.text() == ""

    req.try_prefill()
    assert model.prefills == [[1, 8], [2, 3], [6]]
    assert req.offset == 5 and req.is_prefill_done
    assert req.next_token == 7 and req.text() == "7"


def test_decode_continues_while_a_new_prompt_is_chunked():
    model = CountingModel()
    result = batch_generate(
        model, DigitTokenizer(), ["1", "18236"], batch_size=2, prefill_step=2
    )
    assert model.prefills == [[1], [1, 8], [2, 3], [6]]
    assert model.steps[:4] == [
        ([2, 0], [1, 0]),
        ([3, 0], [2, 0]),
        ([4, 0], [3, 0]),
        ([5, 7], [4, 5]),
    ]
    assert result == [(1, "78"), (0, "2345678")]


def test_requests_keep_their_offsets_as_neighbors_leave_and_join():
    model = CountingModel()
    prompts = ["12", "7", "6"]
    result = batch_generate(
        model, DigitTokenizer(), prompts, batch_size=2, prefill_step=1
    )
    assert prompts == ["12", "7", "6"]
    assert result == [(1, "8"), (2, "78"), (0, "345678")]
    assert model.prefills == [[1], [2], [7], [6]]
    assert model.steps[:3] == [
        ([3, 0], [2, 0]),  # idle slot
        ([4, 8], [3, 1]),  # second request finishes
        ([5, 7], [4, 1]),  # third request reuses the slot
    ]
    model.assert_released_once()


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
    model.assert_released_once()


def test_reject_oversized_prompt_before_allocating_request_cache():
    model = CountingModel()
    with pytest.raises(ValueError, match="max_seq_len"):
        batch_generate(model, DigitTokenizer(), ["123"], max_seq_len=2)
    assert not model.allocated and not model.prefills


def test_failed_detokenizer_setup_allocates_no_cache(monkeypatch):
    model = CountingModel()

    def fail_init(self, tokenizer):
        raise RuntimeError("detokenizer setup failed")

    monkeypatch.setattr(DigitDecoder, "__init__", fail_init)
    with pytest.raises(RuntimeError, match="detokenizer setup failed"):
        batch_generate(model, DigitTokenizer(), ["1"])
    assert not model.allocated


def test_partial_admission_releases_pending_and_active_layers_once(monkeypatch):
    model = CountingModel()
    error = RuntimeError("interrupted admission")
    add = BatchingKvCache.add_request
    batches = []

    def interrupt_after_first_layer(batch, cache, slot):
        add(batch, cache, slot)
        if slot == 0:
            batches.append(batch)
        else:
            # One layer is referenced by both pending and the new slot.
            raise error

    monkeypatch.setattr(BatchingKvCache, "add_request", interrupt_after_first_layer)
    with pytest.raises(RuntimeError) as caught:
        batch_generate(model, DigitTokenizer(), ["8", "1", "23"], batch_size=2)

    assert caught.value is error
    assert len(model.allocated) == 3 * model.num_hidden_layers
    model.assert_released_once()
    assert all(batch.slots == [None, None] for batch in batches)


def test_decode_error_releases_active_and_unfinished_prefill(monkeypatch):
    model = CountingModel()
    update = BatchingKvCache.update_and_fetch

    def fail_during_second_decode(batch, *args, **kwargs):
        if len(model.steps) == 2:
            raise RuntimeError("decode failed during chunked prefill")
        return update(batch, *args, **kwargs)

    monkeypatch.setattr(BatchingKvCache, "update_and_fetch", fail_during_second_decode)
    with pytest.raises(RuntimeError, match="decode failed during chunked prefill"):
        batch_generate(
            model, DigitTokenizer(), ["1", "234"], batch_size=1, prefill_step=2
        )
    assert model.prefills == [[1], [2, 3]]
    model.assert_released_once()
