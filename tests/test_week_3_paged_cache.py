"""Week 3 Day 3: inspect physical pages as well as logical token order."""

import mlx.core as mx
import pytest

from tiny_llm.kv_cache import BatchingKvCache
from tiny_llm.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool


def _tokens(start, count):
    keys = mx.arange(start, start + count, dtype=mx.bfloat16).reshape(1, 1, count, 1)
    return keys, -keys


def test_batch_shares_only_matching_layouts_across_layer_pools():
    layouts = {}
    metadata = []
    for layer in range(3):
        pool = TinyKvPagedPool(page_size=4)
        if layer == 2:
            # A separate request already owns page zero in just this layer.
            blocker = TinyKvPagedCache(pool)
            blocker.update_and_fetch_paged(*_tokens(90, 1))
        batch = BatchingKvCache(2)
        batch.add_request(TinyKvPagedCache(pool), 1)
        keys = mx.full((2, 1, 1, 1), layer + 1, dtype=mx.bfloat16)
        metadata.append(batch.update_and_fetch_paged(keys, -keys, layouts=layouts))

    first, same, different = metadata
    assert first.block_table is same.block_table
    assert first.context_lens is same.context_lens
    assert first.block_table.tolist() == [[-1], [0]]
    assert different.block_table.tolist() == [[-1], [1]]
    assert different.context_lens.tolist() == [0, 1]
    for layer, meta in enumerate(metadata):
        page = meta.block_table[1, 0].item()
        assert meta.key_pages[page, 0, 0, 0].item() == layer + 1


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_cross_page_append_updates_existing_buffers_for_all_heads(dtype):
    pool = TinyKvPagedPool(page_size=4)
    cache = TinyKvPagedCache(pool)
    keys = mx.arange(42, dtype=dtype).reshape(1, 2, 7, 3)
    cache.update_and_fetch_paged(keys[:, :, :3], -keys[:, :, :3])
    cache.materialize()
    first_page = pool.read_page(0)
    mx.eval(*first_page)

    # One token fits on page 0. The next three go to page 1 with a gap between source heads.
    cache.update_and_fetch_paged(keys[:, :, 3:], -keys[:, :, 3:])
    cache.materialize()
    assert cache.page_lens == [4, 3]
    for old_view, dense, expected in zip(first_page, cache.gather_dense(), (keys, -keys), strict=True):
        assert mx.array_equal(old_view, expected[:, :, :4]).item()
        assert mx.array_equal(dense, expected).item()


def test_interleaved_requests_keep_page_order_and_reuse_returned_pages():
    pool = TinyKvPagedPool(page_size=4)
    a, b, c = (TinyKvPagedCache(pool) for _ in range(3))
    a.update_and_fetch_paged(*_tokens(0, 6))
    b.update_and_fetch_paged(*_tokens(20, 3))
    a.update_and_fetch_paged(*_tokens(6, 3))
    assert a.page_ids == [0, 1, 3]
    assert a.page_lens == [4, 4, 1]
    b.release()
    c.update_and_fetch_paged(*_tokens(30, 5))
    assert c.page_ids == [2, 4]
    assert (pool.num_pages, pool.capacity, pool.reused_page_allocations) == (5, 8, 1)

    batch = BatchingKvCache(max_active_requests=3)
    batch.add_request(a, 0)
    batch.add_request(c, 2)
    keys = mx.array([9, 99, 35], dtype=mx.bfloat16).reshape(3, 1, 1, 1)
    metadata = batch.update_and_fetch_paged(keys, -keys, mask="causal")
    assert metadata.key_pages.shape == metadata.value_pages.shape == (5, 1, 4, 1)
    assert metadata.block_table.tolist() == [[0, 1, 3], [-1, -1, -1], [2, 4, -1]]
    assert metadata.context_lens.tolist() == [10, 0, 6]
    assert metadata.mask == "causal"
    for cache, expected in [(a, _tokens(0, 10)), (c, _tokens(30, 6))]:
        for got, want in zip(cache.gather_dense(), expected, strict=True):
            assert mx.array_equal(got, want).item()


def test_batch_failure_undoes_both_reuse_and_growth(monkeypatch):
    pool = TinyKvPagedPool(page_size=2)
    a, b = TinyKvPagedCache(pool), TinyKvPagedCache(pool)
    a.update_and_fetch_paged(*_tokens(0, 6))
    b.update_and_fetch_paged(*_tokens(10, 2))
    a.rewind(2)
    batch = BatchingKvCache(max_active_requests=2)
    batch.add_request(a, 0)
    batch.add_request(b, 1)
    original_write = pool.write_page_slice

    def fail_after_growth(*args):
        original_write(*args)
        if pool.capacity == 8:
            raise RuntimeError("failure after writing page 4")

    keys, values = _tokens(20, 4)
    keys, values = keys.reshape(2, 1, 2, 1), values.reshape(2, 1, 2, 1)
    with monkeypatch.context() as patch:
        patch.setattr(pool, "write_page_slice", fail_after_growth)
        with pytest.raises(RuntimeError, match="page 4"):
            batch.update_and_fetch_paged(keys, values)

    assert (pool.num_pages, pool.num_free_pages, pool.capacity) == (4, 1, 4)
    assert (pool.storage_growths, pool.reused_page_allocations) == (1, 0)
    assert pool.copied_pages_on_growth == pool.copied_bytes_on_growth == 0
    assert (a.page_ids, a.page_lens, a.offset) == ([0, 1], [2, 2], 4)
    assert (b.page_ids, b.page_lens, b.offset) == ([3], [2], 2)
    # Unused slots can retain stale values. Only the visible prefixes must survive.
    for cache, expected in [(a, _tokens(0, 4)), (b, _tokens(10, 2))]:
        for got, want in zip(cache.gather_dense(), expected, strict=True):
            assert mx.array_equal(got, want).item()

    retry = batch.update_and_fetch_paged(keys, values)
    assert retry.block_table.tolist() == [[0, 1, 2], [3, 4, -1]]
    assert (pool.copied_pages_on_growth, pool.copied_bytes_on_growth) == (4, 32)


def test_pool_rejects_invalid_page_lifetimes():
    pool = TinyKvPagedPool(page_size=4)
    page = pool.allocate_page()
    with pytest.raises(ValueError):
        pool.reset()
    with pytest.raises(ValueError):
        pool.write_page_slice(page, 3, *_tokens(0, 2))
    assert pool.storage_nbytes == 0
    pool.write_page_slice(page, 0, *_tokens(0, 2))
    pool.free_page(page)
    with pytest.raises(ValueError):
        pool.free_page(page)
    with pytest.raises(ValueError):
        pool.read_page(page)
    with pytest.raises(ValueError):
        pool.write_page_slice(page, 0, *_tokens(0, 1))
    pool.reset()
    assert pool.storage_nbytes == pool.storage_growths == 0
