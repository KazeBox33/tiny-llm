"""Day 1 regression cases beyond the course's refreshed checkpoint."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tiny_llm.agent import (
    AgentError,
    AgentLimits,
    ToolAction,
    build_system_prompt,
    parse_action,
    run_agent,
)

READ = '{"tool":"read_file","path":"README.md"}'


@pytest.fixture
def workspace():
    return SimpleNamespace(
        available_tools=frozenset({"read_file"}),
        modified_files=(),
        execute=Mock(return_value="README contents\n"),
    )


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        '{"final":"   "}',
        '{"final":"done","tool":"read_file","path":"x"}',
        '{"tool":"read_file","path":"a","path":"b"}',
        '{"tool":"read_file"}',
        '{"tool":"read_file","path":5}',
        '{"tool":"read_file","path":"x","extra":true}',
        '{"tool":"run_command","argv":["test",3]}',
        READ + READ,
    ],
)
def test_reject_ambiguous_or_malformed_response(text):
    with pytest.raises(AgentError):
        parse_action(text)


def test_disabled_and_malformed_requests_return_exact_errors(workspace):
    replies = iter(
        [
            '{"tool":"write_file","path":"x","content":"y"}',
            "bad",
            READ,
            '{"final":"ok"}',
        ]
    )
    history = []
    events = []

    def generate(messages):
        history.append(messages.copy())
        return next(replies)

    run = run_agent("inspect", generate, workspace, on_event=events.append)
    assert run.completed and run.final == "ok"
    assert tuple(events) == run.events
    assert [event.step for event in events] == [1, 2, 3, 4]
    assert "write_file" not in history[0][0]["content"]
    assert "read_file" in history[0][0]["content"]
    for event, messages in zip(events[:-1], history[1:], strict=True):
        assert messages[-2:] == [
            {"role": "assistant", "content": event.response},
            {"role": "user", "content": f"Tool result:\n{event.result}"},
        ]
    workspace.execute.assert_called_once_with(
        ToolAction("read_file", {"path": "README.md"})
    )


def test_repeated_action_stops_before_dispatch_and_invalid_input_resets_streak(
    workspace,
):
    generate = Mock(
        side_effect=[READ, "bad", READ, '{ "path":"README.md", "tool":"read_file" }']
    )
    run = run_agent(
        "inspect", generate, workspace, AgentLimits(max_identical_actions=1)
    )
    assert run.reason == "repeated_action_limit"
    assert len(run.events) == 4
    assert workspace.execute.call_count == 2


def test_context_budget_is_rechecked_after_observation(workspace):
    budget = len(build_system_prompt(workspace)) + len("inspect")
    generate = Mock(return_value=READ)
    run = run_agent(
        "inspect", generate, workspace, AgentLimits(max_context_chars=budget)
    )
    assert run.reason == "context_limit"
    assert generate.call_count == workspace.execute.call_count == 1
