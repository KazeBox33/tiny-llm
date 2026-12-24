"""Week 4, Day 5: compact old effect observations without losing evidence."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from .generation import Message
from .protocol import AgentError, ToolAction, parse_action
from .receipts import EffectReceipt

_RESULT_PREFIX = "Tool result:\n"


@dataclass(frozen=True)
class CompactionResult:
    """One model-visible transcript and the tokens reclaimed from it."""

    messages: tuple[Message, ...]
    compacted_interactions: int
    tokens_before: int
    tokens_after: int
    receipt_ids: tuple[str, ...]

    @property
    def saved_tokens(self) -> int:
        """Return the exact token reduction reported by the supplied counter."""

        return self.tokens_before - self.tokens_after


def _match_receipts(
    messages: list[Message], receipts: Sequence[EffectReceipt]
) -> list[tuple[int, EffectReceipt]]:
    """Pair each eligible observation index with one unused receipt."""

    unused = list(receipts)
    matches = []
    for index, (request, observation) in enumerate(pairwise(messages), start=1):
        if not unused:
            break
        if request["role"] != "assistant" or observation["role"] != "user":
            continue
        content = observation["content"]
        if not content.startswith(_RESULT_PREFIX):
            continue
        try:
            action = parse_action(request["content"])
        except AgentError:
            # The loop also records rejected model responses as tool results.
            continue
        if not isinstance(action, ToolAction):
            continue

        result = content.removeprefix(_RESULT_PREFIX)
        for i, receipt in enumerate(unused):
            if (
                action.tool == receipt.tool
                and action.arguments == receipt.arguments
                and result == receipt.result
            ):
                matches.append((index, unused.pop(i)))
                break
    return matches


def _evidence_message(receipt: EffectReceipt, receipt_id: str, limit: int) -> Message:
    preview = receipt.result[:limit]
    omitted = len(receipt.result) - len(preview)
    if omitted:
        preview += f"\u2026 [{omitted} chars omitted]"
    evidence = {
        "tool": receipt.tool,
        "arguments": receipt.arguments,
        "exit_state": receipt.exit_state,
        "changed_artifacts": receipt.changed_artifacts,
        "result_preview": preview,
        "receipt_id": receipt_id,
    }
    return {
        "role": "user",
        "content": "Completed tool interaction (compacted evidence):\n"
        + json.dumps(evidence, sort_keys=True, separators=(",", ":")),
    }


def compact_completed_interactions(
    messages: list[Message],
    receipts: Sequence[EffectReceipt],
    count_tokens: Callable[[list[Message]], int],
    *,
    keep_recent: int = 1,
    result_preview_chars: int = 160,
) -> CompactionResult:
    """Compact old completed effects when their exact receipt matches."""

    if type(keep_recent) is not int or keep_recent < 0:
        raise ValueError("keep_recent must be a non-negative integer")
    if type(result_preview_chars) is not int or result_preview_chars <= 0:
        raise ValueError("result_preview_chars must be a positive integer")
    for message in messages:
        if not isinstance(message, dict) or not all(
            isinstance(message.get(key), str) for key in ("role", "content")
        ):
            raise ValueError("messages must contain string role and content fields")

    def measure(view: list[Message]) -> int:
        count = count_tokens([dict(message) for message in view])
        if type(count) is not int or count < 0:
            raise ValueError("count_tokens must return a non-negative integer")
        return count

    original = [dict(message) for message in messages]
    before = measure(original)
    unchanged = CompactionResult(tuple(original), 0, before, before, ())
    matches = _match_receipts(original, receipts)
    if len(matches) <= keep_recent:
        return unchanged

    # Replace only observations, preserving the assistant actions and recent tail.
    proposed = original.copy()
    receipt_ids = []
    for index, receipt in matches[: len(matches) - keep_recent]:
        receipt_id = receipt.receipt_id
        proposed[index] = _evidence_message(receipt, receipt_id, result_preview_chars)
        receipt_ids.append(receipt_id)

    after = measure(proposed)
    if after >= before:
        return unchanged
    return CompactionResult(
        tuple(proposed), len(receipt_ids), before, after, tuple(receipt_ids)
    )
