"""Week 4, Day 1: validate one decision per turn and retain an event trace."""

import json
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

from .checkpoint import AgentCheckpoint
from .generation import Generate, Message, initial_messages
from .protocol import (
    AgentAction,
    AgentError,
    FinalAction,
    build_system_prompt,
    parse_action,
)


@dataclass(frozen=True)
class AgentLimits:
    """Budgets that guarantee the loop eventually stops."""

    max_steps: int = 8
    max_context_chars: int = 48_000
    max_invalid_actions: int = 3
    max_identical_actions: int = 2

    def __post_init__(self) -> None:
        """Reject budgets that could disable a stop condition."""

        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{field.name} must be a positive integer")


@dataclass(frozen=True)
class AgentEvent:
    """One auditable model/action/tool interaction."""

    step: int
    response: str
    action: AgentAction | None
    result: str | None


@dataclass(frozen=True)
class AgentRun:
    """One bounded run; ``completed`` means the model returned a valid final."""

    completed: bool
    reason: str
    final: str | None
    events: tuple[AgentEvent, ...]
    modified_files: tuple[str, ...] = ()


def _append_tool_result(
    messages: list[Message], response: str, result: str
) -> list[Message]:
    """Append one assistant response and its tool observation."""

    return [
        *messages,
        {"role": "assistant", "content": response},
        {"role": "user", "content": f"Tool result:\n{result}"},
    ]


def run_agent(
    task: str | None,
    generate: Generate,
    workspace: Any,
    limits: AgentLimits | None = None,
    on_event: Callable[[AgentEvent], None] | None = None,
) -> AgentRun:
    """Run a bounded validated loop over one task.

    ``workspace`` must expose ``available_tools`` (a frozenset of tool names),
    ``execute(action)`` (returning a result string), and ``modified_files``
    (an iterable of paths).
    """

    if task is None:
        raise ValueError("task must not be empty")
    limits = limits or AgentLimits()
    messages = initial_messages(task, build_system_prompt(workspace))
    events: list[AgentEvent] = []
    invalid = identical = 0
    previous = None

    def record(event: AgentEvent) -> None:
        events.append(event)
        if on_event is not None:
            on_event(event)

    def finish(reason: str, final: str | None = None) -> AgentRun:
        return AgentRun(
            completed=reason == "completed",
            reason=reason,
            final=final,
            events=tuple(events),
            modified_files=tuple(sorted(workspace.modified_files)),
        )

    for step in range(1, limits.max_steps + 1):
        if (
            sum(len(message["content"]) for message in messages)
            > limits.max_context_chars
        ):
            return finish("context_limit")

        response = generate(messages)
        try:
            action = parse_action(response, workspace.available_tools)
        except AgentError as error:
            result = f"error: {error}"
            record(AgentEvent(step, response, None, result))
            previous = None
            identical = 0
            invalid += 1
            if invalid >= limits.max_invalid_actions:
                return finish("invalid_action_limit")
        else:
            if isinstance(action, FinalAction):
                record(AgentEvent(step, response, action, None))
                return finish("completed", action.final)

            # Compare parsed arguments so whitespace and key order cannot reset the limit.
            signature = json.dumps([action.tool, action.arguments], sort_keys=True)
            identical = identical + 1 if signature == previous else 1
            previous = signature
            if identical > limits.max_identical_actions:
                record(
                    AgentEvent(step, response, action, "error: repeated action limit")
                )
                return finish("repeated_action_limit")
            result = workspace.execute(action)
            record(AgentEvent(step, response, action, result))

        messages = _append_tool_result(messages, response, result)
    return finish("step_limit")


def run_to_checkpoint(
    task: str,
    generate: Generate,
    workspace: Any,
    after_tool_calls: int = 1,
    limits: AgentLimits | None = None,
) -> AgentCheckpoint:
    """Run until a tool observation is complete, then save model and messages."""

    pass


def resume_agent(
    checkpoint: AgentCheckpoint,
    generate: Generate,
    workspace: Any,
    limits: AgentLimits | None = None,
) -> AgentRun:
    """Restore a fresh model and continue after the saved tool observation."""

    pass
