"""Week 4, Day 6: inspect and steer one paused checkpoint."""

import json
from dataclasses import dataclass
from typing import Any

from .checkpoint import AgentCheckpoint
from .generation import Generate
from .loop import AgentLimits, AgentRun, _resume_validated
from .protocol import AgentError, ToolAction, parse_action

_RESULT_PREFIX = "Tool result:\n"


@dataclass(frozen=True)
class AgentStatus:
    """Public facts available at one complete-observation pause."""

    task: str
    last_action: str
    last_evidence: str
    next_step: str


def _last_observation(checkpoint: AgentCheckpoint) -> tuple[ToolAction, str]:
    """Require a complete tool exchange before inspection or model restore."""

    checkpoint.validate()
    if len(checkpoint.messages) < 2:
        raise AgentError("expected a complete tool observation")
    (role, request), (result_role, result) = checkpoint.messages[-2:]
    if (
        role != "assistant"
        or result_role != "user"
        or not result.startswith(_RESULT_PREFIX)
    ):
        raise AgentError("expected a complete tool observation")

    action = parse_action(request)
    if not isinstance(action, ToolAction):
        raise AgentError("expected a tool action before the observation")
    return action, result.removeprefix(_RESULT_PREFIX)


def inspect_checkpoint(
    checkpoint: AgentCheckpoint, *, evidence_chars: int = 160
) -> AgentStatus:
    """Derive a bounded public status from a complete tool observation."""

    if type(evidence_chars) is not int or evidence_chars <= 0:
        raise ValueError("evidence_chars must be a positive integer")
    action, evidence = _last_observation(checkpoint)
    if len(evidence) > evidence_chars:
        evidence = evidence[: evidence_chars - 1] + "\u2026"
    return AgentStatus(
        task=checkpoint.task,
        last_action=json.dumps(
            {"tool": action.tool, **action.arguments},
            sort_keys=True,
            separators=(",", ":"),
        ),
        last_evidence=evidence,
        next_step=f"resume the model after the completed {action.tool} observation",
    )


def resume_with_steering(
    checkpoint: AgentCheckpoint,
    steering: str,
    generate: Generate,
    workspace: Any,
    limits: AgentLimits | None = None,
) -> AgentRun:
    """Append one visible operator message and resume from the saved prefix."""

    if not isinstance(steering, str) or not steering.strip():
        raise ValueError("steering must not be empty")
    _last_observation(checkpoint)
    return _resume_validated(
        checkpoint,
        generate,
        workspace,
        limits,
        follow_up={"role": "user", "content": f"Operator steering:\n{steering}"},
    )
