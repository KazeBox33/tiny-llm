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
            start = S - k.shape[2]
            batched_keys[i, :, start:, :] = k[0]
            batched_values[i, :, start:, :] = v[0]
            # Right alignment makes this suffix equal to causal_mask(L, S_i).
            batch_mask[i, 0, :, start:] = causal[:, start:]

        if isinstance(mask, mx.array):
            batch_mask = batch_mask + mask
        return batched_keys, batched_values, None, batch_mask

    def update_and_fetch_paged(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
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

        with pool.append_transaction(list(active.values())):
            for i, cache in active.items():
                cache.update_and_fetch_paged(
                    keys[i : i + 1], values[i : i + 1], mask_length, mask
                )

            # Keep the original slot order, including holes. Only page IDs need padding.
            width = max(cache.num_pages for cache in active.values())
            table = [[-1] * width for _ in self.slots]
            lengths = [0] * self.max_active_requests
            for i, cache in active.items():
                table[i][: cache.num_pages] = cache.page_ids
                lengths[i] = cache.offset
            return pool.metadata(
                mx.array(table, dtype=mx.int32), mx.array(lengths, dtype=mx.int32), mask
            )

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
    def __init__(self, capacity: int | None = None):
        if capacity is not None and (
            not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0
        ):
            raise ValueError("capacity must be a non-negative integer or None")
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
        assert key.shape==value.shape
        B,H,S,D=key.shape

        if self.uses_capacity:
            end = self.offset + S
            if end > self.capacity:
                raise ValueError(
                    f"KV cache capacity {self.capacity} exceeded by append ending at {end}"
                )

            if self.key_values is None:
                assert self.offset == 0
                self.key_values = (
                    mx.zeros((B, H, self.capacity, D), dtype=key.dtype),
                    mx.zeros((B, H, self.capacity, D), dtype=value.dtype),
                )
            else:
                stored_key, stored_value = self.key_values
                assert stored_key.shape == stored_value.shape == (B, H, self.capacity, D)
                assert stored_key.dtype == key.dtype
                assert stored_value.dtype == value.dtype

            if S:
                stored_key, stored_value = self.key_values
                start = mx.array([self.offset], dtype=mx.int32)
                self.key_values = (
                    mx.slice_update(stored_key, key, start_indices=start, axes=(2,)),
                    mx.slice_update(stored_value, value, start_indices=start, axes=(2,)),
                )
                self.slice_write_bytes += key.nbytes + value.nbytes
            self.offset = end
            key, value = self._logical_key_values()
            return key, value, self.offset, mask

        if self.key_values is None:
            assert self.offset==0
            self.key_values=(key,value)
            self.offset=S
            return key,value,self.offset,mask

        prev_key,prev_value=self.key_values
        assert prev_key.shape==(B,H,self.offset,D)
        assert prev_value.shape==(B,H,self.offset,D)

        copied_bytes = prev_key.nbytes + prev_value.nbytes
        key=mx.concat([prev_key,key],axis=2)
        value=mx.concat([prev_value,value],axis=2)
        self.key_values=(key,value)
        self.offset+=S
        self.logical_copy_bytes += copied_bytes
        self.physical_growth_copy_bytes += copied_bytes
        self.growth_copy_bytes += copied_bytes
        return key,value,self.offset,mask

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
        if not self.uses_capacity:
            self.key_values = None

    def rewind(self, n: int):
        """撤回末尾 n 个词元，让下一次追加从新的有效长度开始。"""
        if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= self.offset:
            raise ValueError("rewind length must be between zero and the cache length")
        if n == 0:
            return
        self.offset -= n
        if not self.uses_capacity:
            if self.offset == 0:
                self.key_values = None
            else:
                self.key_values = self._logical_key_values()
