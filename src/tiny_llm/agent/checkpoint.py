"""Week 4, Day 4: bind a conversation to an in-memory model snapshot."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from .generation import Message
from .protocol import AgentError


@dataclass(frozen=True)
class ModelCheckpoint:
    """Small fake-model snapshot needed for deterministic course resumption."""

    conversation_position: int
    response_index: int
    cached_token_ids: tuple[int, ...]
    layer_offsets: tuple[int, ...]

    def __post_init__(self) -> None:
        positions = (self.conversation_position, self.response_index)
        if any(type(value) is not int or value < 0 for value in positions):
            raise AgentError("checkpoint positions must be non-negative integers")
        if not isinstance(self.cached_token_ids, tuple) or any(
            type(token) is not int or token < 0 for token in self.cached_token_ids
        ):
            raise AgentError("cached token ids must be non-negative integers")
        prefix_length = len(self.cached_token_ids)
        if (
            not isinstance(self.layer_offsets, tuple)
            or not self.layer_offsets
            or any(
                type(offset) is not int or offset != prefix_length
                for offset in self.layer_offsets
            )
        ):
            raise AgentError("layer offsets must match the cached token prefix")


@dataclass(frozen=True)
class AgentCheckpoint:
    """Conversation and model state saved after one complete tool observation."""

    checkpoint_id: str
    task: str
    messages: tuple[tuple[str, str], ...]
    model: ModelCheckpoint

    def validate(self) -> None:
        """Reject a checkpoint whose identity or conversation position changed."""

        if self.checkpoint_id != _checkpoint_id(self.task, self.messages, self.model):
            raise AgentError("checkpoint identity does not match its content")


def _checkpoint_id(
    task: str, messages: tuple[tuple[str, str], ...], model: ModelCheckpoint
) -> str:
    """Validate the same boundary on creation and before restoring a model."""

    if not isinstance(task, str) or not task.strip():
        raise AgentError("checkpoint task must not be empty")
    if not isinstance(messages, tuple) or not messages:
        raise AgentError("checkpoint messages are invalid")
    for message in messages:
        if (
            not isinstance(message, tuple)
            or len(message) != 2
            or message[0] not in ("system", "user", "assistant")
            or not isinstance(message[1], str)
        ):
            raise AgentError("checkpoint messages are invalid")
    if not isinstance(model, ModelCheckpoint):
        raise AgentError("invalid model checkpoint")
    if model.conversation_position != len(messages):
        raise AgentError("model position does not match the conversation")

    payload = {"task": task, "messages": messages, "model": asdict(model)}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def create_checkpoint(
    task: str, messages: list[Message], model: ModelCheckpoint
) -> AgentCheckpoint:
    """Freeze one conversation boundary and bind it to the fake-model state."""

    try:
        frozen = tuple((msg["role"], msg["content"]) for msg in messages)
    except (KeyError, TypeError) as exc:
        raise AgentError("checkpoint messages are invalid") from exc
    return AgentCheckpoint(_checkpoint_id(task, frozen, model), task, frozen, model)
