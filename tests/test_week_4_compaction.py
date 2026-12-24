"""Receipt matching and model-input boundaries beyond the Day 5 fixtures."""

import json
from dataclasses import replace

import pytest

from tiny_llm.agent import EffectReceipt, compact_completed_interactions


def _count(messages):
    return sum(len(message["content"]) for message in messages)


def _command(call_id="first", result="failed\n" * 150):
    return EffectReceipt(
        call_id, "run_command", {"argv": ["validate"]}, "error", result
    )


def _pair(receipt):
    return [
        {
            "role": "assistant",
            "content": '{ "argv": ["validate"], "tool": "run_command" }',
        },
        {"role": "user", "content": "Tool result:\n" + receipt.result},
    ]


def test_recent_tail_counts_only_receipted_effects_and_keeps_failure_evidence():
    old = _command()
    recent = _command("second", "another error\n" * 80)
    read = [
        {"role": "assistant", "content": '{"tool":"read_file","path":"log"}'},
        {"role": "user", "content": "Tool result:\n" + old.result},
    ]
    messages = _pair(old) + _pair(recent) + read
    view = compact_completed_interactions(
        messages, [recent, old], _count, keep_recent=1, result_preview_chars=7
    )
    assert view.receipt_ids == (old.receipt_id,)
    assert view.messages[2:] == tuple(messages[2:])
    record = json.loads(view.messages[1]["content"].split("\n", 1)[1])
    assert record["exit_state"] == "error"
    assert record["result_preview"] == "failed\n\u2026 [1043 chars omitted]"
    assert record["arguments"] == old.arguments
    assert messages[1]["content"] == "Tool result:\n" + "failed\n" * 150
    assert old.result == "failed\n" * 150


def test_identical_commands_cannot_reuse_one_receipt():
    command = _command()
    second = replace(command, tool_call_id="second")
    messages = _pair(command) * 3
    view = compact_completed_interactions(
        messages, [command, second], _count, keep_recent=0
    )
    assert view.receipt_ids == (command.receipt_id, second.receipt_id)
    assert view.messages[-2:] == tuple(messages[-2:])


def test_rejected_action_does_not_consume_evidence_for_a_later_valid_call():
    command = _command()
    rejected = _pair(command)
    rejected[0]["content"] = '{"tool":"x","tool":"run_command","argv":["validate"]}'
    view = compact_completed_interactions(
        rejected + _pair(command), [command], _count, keep_recent=0
    )
    assert view.messages[:2] == tuple(rejected)
    assert view.receipt_ids == (command.receipt_id,)


def test_short_observation_is_retained_and_copies_are_isolated():
    command = _command(result="error")
    messages = _pair(command)

    def count_and_clear(view):
        size = _count(view)
        view[0].clear()
        return size

    view = compact_completed_interactions(
        messages, [command], count_and_clear, keep_recent=0
    )
    assert view.saved_tokens == 0
    assert view.receipt_ids == ()
    assert view.messages == tuple(_pair(command))
    view.messages[1].clear()
    assert messages == _pair(command)


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_invalid_count_for_the_proposed_view_is_rejected(bad):
    command = _command()
    counts = iter([1000, bad])
    with pytest.raises(ValueError, match="count_tokens"):
        compact_completed_interactions(
            _pair(command), [command], lambda _: next(counts), keep_recent=0
        )
