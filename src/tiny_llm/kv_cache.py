from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

import mlx.core as mx

from .attention import causal_mask

if TYPE_CHECKING:
    from .paged_kv_cache import PagedKvMetadata


class TinyKvCache(ABC):
    offset: int

    @abstractmethod
    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int | None, mx.array | str | None]:
        """
        Update the key-value cache and fetch the updated key-value cache.

        Args:
            key: The key to update the cache with.
            value: The value to update the cache with.
            mask_length: The length of the mask (only used in batching mode)
            mask: The mask to use (only used in batching mode)

        Returns:
            Updated keys, values, sequence length and mask. A batch has no
            single sequence length, so its third return value is None.
        """

    def materialize(self):
        """Finish pending cache writes before the next prefill chunk."""

    def release(self):
        """Release any storage owned by this request."""


class BatchingKvCache(TinyKvCache):
    def __init__(self, max_active_requests: int, max_seq_len: int | None = None):
        self.max_active_requests = max_active_requests
        self.max_seq_len = max_seq_len
        self.slots: list[TinyKvCache | None] = [None] * max_active_requests
        # Logical bytes copied into dense decode batches, not GPU bus traffic.
        self.staging_copy_bytes = 0
        self.last_batch_bytes = 0

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, None, mx.array]:
        if (
            keys.ndim != 4
            or keys.shape != values.shape
            or keys.shape[0] != self.max_active_requests
        ):
            raise ValueError("expected matching [slots, heads, tokens, dim] keys and values")
        B, H, tokens, D = keys.shape
        L = tokens if mask_length is None else mask_length

        # Determine the live width and check limits before advancing any slot.
        active = [(i, cache) for i, cache in enumerate(self.slots) if cache is not None]
        S = tokens
        for i, cache in active:
            end = cache.offset + tokens
            if self.max_seq_len is not None and end > self.max_seq_len:
                raise ValueError(f"slot {i} exceeds max_seq_len")
            if (
                isinstance(cache, TinyKvFullCache)
                and cache.capacity is not None
                and end > cache.capacity
            ):
                raise ValueError(f"slot {i} exceeds KV cache capacity")
            S = max(S, end)

        batched_keys = mx.zeros((B, H, S, D), dtype=keys.dtype)
        batched_values = mx.zeros((B, H, S, D), dtype=values.dtype)
        batch_mask = mx.full((B, 1, L, S), -mx.inf, dtype=keys.dtype)
        causal = causal_mask(L, S, keys.dtype)
        if isinstance(mask, mx.array):
            mask = mx.broadcast_to(mask, batch_mask.shape)
        elif mask not in (None, "causal"):
            raise ValueError(f"unsupported attention mask: {mask}")

        # Only real tokens enter the per-request caches. Padding is temporary.
        for i, cache in active:
            k, v, _, _ = cache.update_and_fetch(keys[i : i + 1], values[i : i + 1])
            self.staging_copy_bytes += k.nbytes + v.nbytes
            start = S - k.shape[2]
            batched_keys[i, :, start:, :] = k[0]
            batched_values[i, :, start:, :] = v[0]
            # Right alignment makes this suffix equal to causal_mask(L, S_i).
            batch_mask[i, 0, :, start:] = causal[:, start:]

        if isinstance(mask, mx.array):
            batch_mask = batch_mask + mask
        self.last_batch_bytes = batched_keys.nbytes + batched_values.nbytes
        return batched_keys, batched_values, None, batch_mask

    def update_and_fetch_paged(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
        *,
        layouts: dict | None = None,
    ) -> "PagedKvMetadata":
        from .paged_kv_cache import TinyKvPagedCache

        if (
            keys.ndim != 4
            or keys.shape != values.shape
            or keys.shape[0] != self.max_active_requests
        ):
            raise ValueError("expected matching [slots, heads, tokens, dim] keys and values")

        active: dict[int, TinyKvPagedCache] = {}
        pool = None
        for i, cache in enumerate(self.slots):
            if cache is None:
                continue
            if not isinstance(cache, TinyKvPagedCache):
                raise ValueError("paged batches require a paged cache in every active slot")
            if pool is not None and cache.pool is not pool:
                raise ValueError("all slots must share one layer's page pool")
            pool = cache.pool
            if (
                self.max_seq_len is not None
                and cache.offset + keys.shape[2] > self.max_seq_len
            ):
                raise ValueError(f"slot {i} exceeds max_seq_len")
            pool.validate_chunk(keys[i : i + 1], values[i : i + 1])
            active[i] = cache
        if pool is None:
            raise ValueError("a paged batch needs at least one active request")

        self.last_batch_bytes = 0
        with pool.append_transaction(list(active.values())):
            for i, cache in active.items():
                cache.update_and_fetch_paged(
                    keys[i : i + 1], values[i : i + 1], mask_length, mask
                )

            # Independent layer pools may assign different page IDs. Share only
            # identical layouts within this forward pass, never the K/V storage.
            rows = tuple(tuple(c.page_ids) if c else () for c in self.slots)
            lengths = tuple(c.offset if c else 0 for c in self.slots)
            signature = (rows, lengths)
            if layouts is not None and signature in layouts:
                table, lens = layouts[signature]
            else:
                width = max(map(len, rows))
                table = mx.array(
                    [row + (-1,) * (width - len(row)) for row in rows], dtype=mx.int32
                )
                lens = mx.array(lengths, dtype=mx.int32)
                if layouts is not None:
                    layouts[signature] = table, lens
            return pool.metadata(table, lens, mask)

    def add_request(self, prefilled: TinyKvCache, id: int):
        if not 0 <= id < self.max_active_requests:
            raise IndexError("invalid decode slot")
        if self.slots[id] is not None or prefilled in self.slots:
            raise ValueError("decode slot or request is already in use")
        self.slots[id] = prefilled

    def remove_request(self, id: int):
        if not 0 <= id < self.max_active_requests:
            raise IndexError("invalid decode slot")
        cache = self.slots[id]
        if cache is not None:
            cache.release()
            self.slots[id] = None


class TinyKvFullCache(TinyKvCache):
    def __init__(self, capacity: int | None = None, growth_step: int = 256):
        if capacity is not None and (type(capacity) is not int or capacity < 0):
            raise ValueError("capacity must be a non-negative integer or None")
        if type(growth_step) is not int or growth_step <= 0:
            raise ValueError("growth_step must be a positive integer")
        self.growth_step = growth_step
        self.key_values = None
        self.offset = 0
        self.capacity = capacity
        # 累计记录代码路径中的数据移动量，不代表硬件实测流量。
        self.logical_copy_bytes = 0
        self.physical_growth_copy_bytes = 0
        self.slice_write_bytes = 0
        self.growth_copy_bytes = 0

    @property
    def uses_capacity(self) -> bool:
        return self.capacity is not None

    @property
    def allocated_capacity(self) -> int:
        return 0 if self.key_values is None else self.key_values[0].shape[2]

    def _logical_key_values(self) -> tuple[mx.array, mx.array]:
        """只返回有效历史，不把尚未使用的容量交给注意力。"""
        key, value = self.key_values
        return key[:, :, : self.offset, :], value[:, :, : self.offset, :]

    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        if key.ndim != 4 or key.shape != value.shape or key.dtype != value.dtype:
            raise ValueError("expected matching [B, H, S, D] keys and values")
        batch, heads, tokens, dim = key.shape
        end = self.offset + tokens
        if self.capacity is not None and end > self.capacity:
            raise ValueError(
                f"KV cache capacity {self.capacity} exceeded by append ending at {end}"
            )
        allocated = self.allocated_capacity
        if self.key_values is not None:
            stored_key, stored_value = self.key_values
            if stored_key.shape != (batch, heads, allocated, dim) or stored_key.dtype != key.dtype:
                raise ValueError("K/V layout must match the existing cache")

        if self.key_values is None or end > allocated:
            # Grow only on a chunk boundary. Never copy abandoned tokens after rewind.
            target = ((end + self.growth_step - 1) // self.growth_step) * self.growth_step
            if self.capacity is not None:
                target = min(target, self.capacity)
            stored_key = mx.zeros((batch, heads, target, dim), dtype=key.dtype)
            stored_value = mx.zeros_like(stored_key)
            if self.offset:
                old_key, old_value = self._logical_key_values()
                stored_key[:, :, : self.offset] = old_key
                stored_value[:, :, : self.offset] = old_value
                copied = old_key.nbytes + old_value.nbytes
                self.logical_copy_bytes += copied
                self.physical_growth_copy_bytes += copied
                self.growth_copy_bytes += copied

        if tokens:
            start = mx.array([self.offset], dtype=mx.int32)
            stored_key = mx.slice_update(stored_key, key, start_indices=start, axes=(2,))
            stored_value = mx.slice_update(stored_value, value, start_indices=start, axes=(2,))
            self.slice_write_bytes += key.nbytes + value.nbytes
        self.key_values = stored_key, stored_value
        self.offset = end
        key, value = self._logical_key_values()
        return key, value, self.offset, mask

    def materialize(self):
        if self.key_values is not None:
            mx.eval(*self.key_values)

    def release(self):
        """Drop the request's K/V storage, even when capacity is reserved."""
        self.key_values = None
        self.offset = 0

    def reset(self):
        """清空有效历史；容量模式保留存储，累计计数保持不变。"""
        self.offset = 0

    def rewind(self, n: int):
        """撤回末尾 n 个词元，让下一次追加从新的有效长度开始。"""
        if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= self.offset:
            raise ValueError("rewind length must be between zero and the cache length")
        if n == 0:
            return
        self.offset -= n
