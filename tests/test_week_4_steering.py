"""Regression checks for the Day 6 pause, status and resume boundaries."""

from unittest.mock import Mock

import pytest

from tiny_llm.agent import (
    AgentError,
    AgentLimits,
    ModelCheckpoint,
    ToolPolicy,
    Workspace,
    create_checkpoint,
    inspect_checkpoint,
    resume_with_steering,
)


def _paused(request='{"tool":"read_file","path":"a"}', result="Tool result:\nabc"):
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "inspect"},
        {"role": "assistant", "content": request},
        {"role": "user", "content": result},
    ]
    tokens = tuple(len(message["content"]) for message in messages)
    return create_checkpoint("inspect", messages, ModelCheckpoint(4, 1, tokens, (4,)))


@pytest.mark.parametrize("limit", [True, -1, 1.5])
def test_preview_requires_a_positive_integer(limit):
    with pytest.raises(ValueError, match="evidence_chars"):
        inspect_checkpoint(_paused(), evidence_chars=limit)


def test_preview_limit_does_not_truncate_the_restored_history(tmp_path):
    checkpoint = _paused()
    assert inspect_checkpoint(checkpoint, evidence_chars=1).last_evidence == "\u2026"
    assert inspect_checkpoint(checkpoint, evidence_chars=3).last_evidence == "abc"
    fresh = Mock(return_value='{"final":"done"}')
    resume_with_steering(checkpoint, "report", fresh, Workspace(ToolPolicy(tmp_path)))
    fresh.restore_checkpoint.assert_called_once_with(checkpoint.model)
    messages = fresh.call_args.args[0]
    assert [(m["role"], m["content"]) for m in messages[:-1]] == list(
        checkpoint.messages
    )
    assert messages[-1] == {"role": "user", "content": "Operator steering:\nreport"}


@pytest.mark.parametrize(
    "checkpoint",
    [
        _paused(request='{"tool":"read_file","path":"a","path":"b"}'),
        _paused(request='{"final":"done"}'),
        _paused(result="not an observation"),
    ],
)
def test_invalid_exchange_never_restores_or_executes(checkpoint):
    fresh, workspace = Mock(), Mock()
    with pytest.raises(AgentError):
        resume_with_steering(checkpoint, "continue", fresh, workspace)
    fresh.restore_checkpoint.assert_not_called()
    fresh.assert_not_called()
    workspace.execute.assert_not_called()


def test_steering_counts_toward_the_existing_context_budget(tmp_path):
    checkpoint = _paused()
    prefix_size = sum(len(content) for _, content in checkpoint.messages)
    fresh = Mock()
    result = resume_with_steering(
        checkpoint,
        "continue",
        fresh,
        Workspace(ToolPolicy(tmp_path)),
        AgentLimits(max_context_chars=prefix_size),
    )
    assert result.reason == "context_limit"
    fresh.assert_not_called()


def test_steering_cannot_enable_a_disabled_tool(tmp_path):
    workspace = Workspace(ToolPolicy(tmp_path))
    fresh = Mock(return_value='{"tool":"write_file","path":"a","content":"x"}')
    result = resume_with_steering(
        _paused(),
        "write the file",
        fresh,
        workspace,
        AgentLimits(max_invalid_actions=1),
    )
    assert result.reason == "invalid_action_limit"
    assert "not enabled" in result.events[0].result
    assert not (tmp_path / "a").exists()
    assert workspace.receipt_store.get("call-1") is None
