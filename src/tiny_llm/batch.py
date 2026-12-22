from copy import copy
from datetime import datetime
from typing import Any

import mlx.core as mx
from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, TokenizerWrapper

from .kv_cache import BatchingKvCache


def _step(model, y, offsets, kv_cache):
    # Greedy decoding needs only the last position and no softmax.
    logits = model(y, offsets, kv_cache, logits_to_keep=1)
    return mx.argmax(logits[:, -1, :], axis=-1)


class Request:
    def __init__(
        self,
        model: Any,
        tokenizer: TokenizerWrapper,
        prompt: str,
        prefill_max_step: int = 128,
        prompt_idx: int = 0,
        max_seq_len: int | None = None,
    ):
        if prefill_max_step <= 0:
            raise ValueError("prefill_max_step must be positive")
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not ids:
            raise ValueError("prompt must contain at least one token")
        if max_seq_len is not None and len(ids) > max_seq_len:
            raise ValueError(
                f"prompt length {len(ids)} exceeds max_seq_len={max_seq_len}"
            )

        self.prompt = prompt
        self.model = model
        detokenizer = tokenizer.detokenizer
        if isinstance(detokenizer, BPEStreamingDetokenizer):
            # Share the read-only vocabulary, but reset each request's text and tokens.
            self.detokenizer = copy(detokenizer)
            self.detokenizer.reset()
        else:
            self.detokenizer = type(detokenizer)(tokenizer._tokenizer)
        self.prefill_tokens = mx.array(ids, dtype=mx.int32)
        self.prefill_max_step = prefill_max_step
        self.max_seq_len = max_seq_len
        self.is_done = False
        self.is_prefill_done = False
        self.eos_token_id = tokenizer.eos_token_id
        self.eos_token_ids = getattr(tokenizer, "eos_token_ids", {self.eos_token_id})
        self.next_token = None
        self.offset = 0
        self.prompt_idx = prompt_idx
        # Allocate last so initialization errors cannot strand a cache.
        self.kv_cache = model.create_kv_cache()

    def try_prefill(self):
        """Advance one prompt chunk, yielding to active decodes between chunks."""
        if self.is_prefill_done:
            raise ValueError("prefill called after done")

        start = self.offset
        chunk = self.prefill_tokens[start : start + self.prefill_max_step]
        token = _step(self.model, chunk[None, :], [start], self.kv_cache)
        # The last layer depends on all earlier layers. Evaluate it first so
        # chunked prefill does not wait for a separate GPU submission per layer.
        for layer_cache in reversed(self.kv_cache):
            layer_cache.materialize()

        self.offset += chunk.size
        self.is_prefill_done = self.offset == self.prefill_tokens.size
        if self.is_prefill_done:
            # Only the last prompt position predicts the first generated token.
            self.decode_done(token.item(), update_offset=False)

    def decode_done(self, token, update_offset=True):
        if self.is_done:
            raise ValueError("decode called after done")
        # offset counts cached inputs. The prediction has not entered the cache yet.
        if update_offset:
            self.offset += 1
        self.is_done = token in self.eos_token_ids or (
            self.max_seq_len is not None and self.offset >= self.max_seq_len
        )
        if not self.is_done:
            self.detokenizer.add_token(token)
            self.next_token = token
            self.is_done = (
                self.max_seq_len is not None and self.offset + 1 >= self.max_seq_len
            )
        if self.is_done and hasattr(self.detokenizer, "finalize"):
            self.detokenizer.finalize()

    def text(self):
        return self.detokenizer.text


def _print_progress(
    requests: list[Request | None],
    pending_prefill_request: Request | None,
    queue_size: int,
    progress_cnt: int,
    start_time: datetime,
):
    print(f"  --- {datetime.now() - start_time}")
    animation_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    animation_frame = animation_frames[progress_cnt % len(animation_frames)]
    for i, request in enumerate(requests):
        if request is None:
            print(f"  Decode #{i}: idle", flush=True)
        else:
            text_preview = request.text()[-80:].replace("\n", " ")
            print(
                f"{animation_frame} Decode [req {request.prompt_idx}, {request.offset}]: {text_preview}",
                flush=True,
            )
    if pending_prefill_request is not None:
        if pending_prefill_request.is_prefill_done:
            print(
                f"  Prefill [req {pending_prefill_request.prompt_idx}]: done, waiting for slot, {queue_size} requests in queue",
                flush=True,
            )
            return
        precentage = (
            pending_prefill_request.offset / pending_prefill_request.prefill_tokens.size
        ) * 100
        print(
            f"{animation_frame} Prefill [req {pending_prefill_request.prompt_idx}]: {precentage:.2f}% ({pending_prefill_request.prefill_tokens.size - pending_prefill_request.offset} remaining tokens)",
            flush=True,
        )
    else:
        print(f"  Prefill: idle, {queue_size} requests in queue", flush=True)


def batch_generate(
    model: Any,
    tokenizer: TokenizerWrapper,
    prompts: list[str],
    max_seq_len=512,
    batch_size=5,
    prefill_step=128,
):
    """Return (original prompt index, generated text) in completion order."""
    if batch_size <= 0 or max_seq_len <= 0 or prefill_step <= 0:
        raise ValueError("batch_size, max_seq_len and prefill_step must be positive")

    decode_requests: list[Request | None] = [None] * batch_size
    kv_cache = [
        BatchingKvCache(max_active_requests=batch_size, max_seq_len=max_seq_len)
        for _ in range(model.num_hidden_layers)
    ]
    result = []
    pending: Request | None = None
    next_idx = 0
    progress_cnt = 0
    start_time = datetime.now()

    try:
        while next_idx < len(prompts) or pending is not None or any(decode_requests):
            # Keep the same pending request across chunks and while waiting for a slot.
            if pending is None and next_idx < len(prompts):
                pending = Request(
                    model,
                    tokenizer,
                    prompts[next_idx],
                    prefill_max_step=prefill_step,
                    prompt_idx=next_idx,
                    max_seq_len=max_seq_len,
                )
                next_idx += 1

            if pending is not None:
                if not pending.is_prefill_done:
                    pending.try_prefill()

                if pending.is_done:
                    result.append((pending.prompt_idx, pending.text()))
                    for layer_cache in pending.kv_cache:
                        layer_cache.release()
                    pending = None
                elif pending.is_prefill_done and None in decode_requests:
                    slot = decode_requests.index(None)
                    for batch, layer_cache in zip(
                        kv_cache, pending.kv_cache, strict=True
                    ):
                        batch.add_request(layer_cache, slot)
                    decode_requests[slot] = pending
                    pending = None

            if any(decode_requests):
                # Keep the same row for each request across every layer. Idle rows are masked.
                tokens = [req.next_token if req else 0 for req in decode_requests]
                offsets = [req.offset if req else 0 for req in decode_requests]
                inputs = mx.array(tokens, dtype=mx.int32)[:, None]
                predictions = _step(model, inputs, offsets, kv_cache).tolist()

                for slot, req in enumerate(decode_requests):
                    if req is None:
                        continue
                    req.decode_done(predictions[slot])
                    if req.is_done:
                        for batch in kv_cache:
                            batch.remove_request(slot)
                        result.append((req.prompt_idx, req.text()))
                        decode_requests[slot] = None

            _print_progress(
                decode_requests,
                pending,
                len(prompts) - next_idx,
                progress_cnt,
                start_time,
            )
            progress_cnt += 1
    finally:
        # Admission may stop after only some layers have entered the new slot.
        unassigned = {}
        if pending is not None:
            unassigned = {id(layer): layer for layer in pending.kv_cache}
        for batch in kv_cache:
            for slot, layer in enumerate(batch.slots):
                if layer is not None:
                    batch.remove_request(slot)
                    unassigned.pop(id(layer), None)
        for layer in unassigned.values():
            layer.release()
    return result
