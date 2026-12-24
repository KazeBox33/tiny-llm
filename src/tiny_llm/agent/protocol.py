"""Validate one model decision before the workspace sees it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


class AgentError(ValueError):
    """A recoverable error that can be returned to the model."""


@dataclass(frozen=True)
class FinalAction:
    """Week 4, Day 1: a model response that finishes the task."""

    final: str


@dataclass(frozen=True)
class ToolAction:
    """Week 4, Day 1: one validated tool request from the model."""

    tool: str
    arguments: dict[str, Any]


AgentAction = FinalAction | ToolAction


TOOL_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "list_files": (frozenset(), frozenset({"path"})),
    "read_file": (frozenset({"path"}), frozenset()),
    "write_file": (frozenset({"path", "content"}), frozenset()),
    "edit_file": (frozenset({"path", "old", "new"}), frozenset()),
    "run_command": (frozenset({"argv"}), frozenset()),
}


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # json.loads would otherwise silently keep the last duplicate field.
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise AgentError(f"duplicate field: {key}")
        fields[key] = value
    return fields


def parse_action(
    response: str,
    available_tools: frozenset[str] | None = None,
) -> AgentAction:
    """Week 4, Day 1: strictly parse and validate exactly one JSON action."""

    try:
        fields = json.loads(response, object_pairs_hook=_unique_fields)
    except AgentError:
        raise
    except (ValueError, RecursionError) as exc:
        raise AgentError("response is not valid JSON") from exc
    if not isinstance(fields, dict):
        raise AgentError("expected a JSON object")

    if "final" in fields:
        final = fields["final"]
        if len(fields) != 1 or not isinstance(final, str) or not final.strip():
            raise AgentError("expected only a non-empty final string")
        return FinalAction(final)

    tool = fields.pop("tool", None)
    if not isinstance(tool, str) or tool not in TOOL_FIELDS:
        raise AgentError("missing or unknown tool")
    if available_tools is not None and tool not in available_tools:
        raise AgentError(f"tool is not enabled: {tool}")

    required, optional = TOOL_FIELDS[tool]
    missing = required - fields.keys()
    extra = fields.keys() - required - optional
    if missing:
        raise AgentError(f"missing fields for {tool}: {', '.join(sorted(missing))}")
    if extra:
        raise AgentError(f"unexpected fields for {tool}: {', '.join(sorted(extra))}")
    for key, value in fields.items():
        if key == "argv":
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(arg, str) for arg in value)
                or not value[0].strip()
            ):
                raise AgentError("argv must be a list of strings with a command")
        elif not isinstance(value, str):
            raise AgentError(f"{key} must be a string")
        elif (key == "path" and not value.strip()) or (key == "old" and not value):
            raise AgentError(f"{key} must not be empty")
    return ToolAction(tool, fields)


def build_system_prompt(workspace: Any) -> str:
    """Week 4, Day 1: describe only the tools authorized for this run."""

    examples = {
        "list_files": {"path": "."},
        "read_file": {"path": "README.md"},
        "write_file": {"path": "notes.txt", "content": "text"},
        "edit_file": {"path": "notes.txt", "old": "before", "new": "after"},
        "run_command": {"argv": ["command", "argument"]},
    }
    lines = [
        "You are a coding agent. Reply with exactly one JSON object per turn.",
        "Do not include Markdown or extra text.",
    ]
    for tool in sorted(workspace.available_tools):
        if tool in examples:
            action = {"tool": tool, **examples[tool]}
            lines.append(
                "Request a tool like this: " + json.dumps(action, separators=(",", ":"))
            )
    if workspace.available_tools:
        lines.append(
            "For workspace facts, request a tool first and wait for its Tool result. "
            "Do not guess file contents. Correct rejected requests using the error."
        )
    lines.append('When finished, answer with {"final":"your answer"}.')
    return "\n".join(lines)
