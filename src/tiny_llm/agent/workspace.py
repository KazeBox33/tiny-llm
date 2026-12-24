"""Week 4, Day 3: inspect a workspace and approve specific local effects."""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISDIR, S_ISREG

from .protocol import AgentError, ToolAction
from .receipts import EffectReceipt, ReceiptStore

_MAX_COMMAND_OUTPUT_CHARS = 16_000
_PROTECTED_NAMES = frozenset(
    {".aws", ".env", ".git", ".ssh", "credentials", "id_ed25519", "id_rsa"}
)


def _is_protected(name: str) -> bool:
    name = name.casefold()
    return (
        name in _PROTECTED_NAMES
        or name.startswith(".env.")
        or name.endswith((".key", ".pem"))
    )


def _valid_argv(parts: Sequence[str]) -> bool:
    return bool(parts) and all(
        isinstance(part, str) and part and "\0" not in part for part in parts
    )


@dataclass(frozen=True)
class ApprovalDecision:
    """One operator approval or a model-visible denial reason."""

    approved: bool
    reason: str = ""

    def __post_init__(self) -> None:
        # TODO: validate the decision and require a reason for denials.
        pass


@dataclass(frozen=True)
class ToolPolicy:
    """Tools and limits authorized for one explicit workspace root."""

    root: Path
    max_file_bytes: int = 64 * 1024
    max_list_entries: int = 200
    allow_writes: bool = False
    allowed_commands: tuple[tuple[str, ...], ...] = ()
    max_write_bytes: int = 64 * 1024
    command_timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        for limit in (self.max_file_bytes, self.max_list_entries, self.max_write_bytes):
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError("workspace limits must be positive integers")
        if type(self.allow_writes) is not bool:
            raise ValueError("allow_writes must be a boolean")
        timeout = self.command_timeout_seconds
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("command timeout must be finite and positive")
        if not isinstance(self.allowed_commands, tuple) or any(
            not isinstance(command, tuple) or not _valid_argv(command)
            for command in self.allowed_commands
        ):
            raise ValueError(
                "allowed commands must be tuples of non-empty strings without NUL"
            )

        root = Path(self.root)
        if root.is_symlink():
            raise ValueError("workspace root must not be a symlink")
        if not root.is_dir():
            raise ValueError("workspace root must be an existing directory")
        object.__setattr__(self, "root", root.resolve())


@dataclass(frozen=True)
class _FileChange:
    """Hold the proposed bytes and the version the operator was asked to replace."""

    relative: str
    expected: str | None
    data: bytes


@dataclass
class Workspace:
    """Run tools in a trusted local project. This is not a sandbox."""

    policy: ToolPolicy
    confirm_tool: Callable[[ToolAction], bool | ApprovalDecision] | None = None
    receipt_store: ReceiptStore = field(default_factory=ReceiptStore)
    _observed: dict[str, str] = field(default_factory=dict, init=False)
    _modified: set[str] = field(default_factory=set, init=False)
    _next_call_number: int = field(default=1, init=False)

    @property
    def available_tools(self) -> frozenset[str]:
        """Return only the tools enabled by this policy."""

        tools = {"list_files", "read_file"}
        if self.policy.allow_writes:
            tools.update({"write_file", "edit_file"})
        if self.policy.allowed_commands:
            tools.add("run_command")
        return frozenset(tools)

    @property
    def modified_files(self) -> tuple[str, ...]:
        """Return the files changed by this workspace in sorted order."""

        return tuple(sorted(self._modified))

    def resolve_path(self, raw: str, *, must_exist: bool = True) -> Path:
        """Resolve one relative path without traversal or symlinks."""

        if not isinstance(raw, str) or not raw.strip() or "\0" in raw:
            raise AgentError("expected a non-empty relative path")
        relative = Path(raw)
        if relative.is_absolute() or ".." in relative.parts:
            raise AgentError("path must be relative and stay in the workspace")

        root = self.policy.root
        current = root
        try:
            # Check each component before resolve() can follow a symlink.
            for part in relative.parts:
                if _is_protected(part):
                    raise AgentError("path is not accessible")
                current = current / part
                if current.is_symlink():
                    raise AgentError("symlinks are not accessible")
            resolved = current.resolve(strict=must_exist)
        except (OSError, RuntimeError, UnicodeError) as exc:
            raise AgentError("path is not accessible") from exc
        if not resolved.is_relative_to(root):
            raise AgentError("path is outside the workspace")
        return resolved

    def list_files(self, raw: str = ".") -> str:
        """List one directory, bounded by the policy."""

        path = self.resolve_path(raw)
        lines = []
        try:
            for child in sorted(path.iterdir(), key=lambda p: p.name):
                if _is_protected(child.name):
                    continue
                mode = child.lstat().st_mode
                if S_ISDIR(mode):
                    kind = "dir"
                elif S_ISREG(mode):
                    kind = "file"
                else:
                    continue
                relative = child.relative_to(self.policy.root)
                lines.append(f"{kind} {relative.as_posix()}")
                if len(lines) == self.policy.max_list_entries:
                    break
        except NotADirectoryError as exc:
            raise AgentError("path is not a directory") from exc
        except OSError as exc:
            raise AgentError("could not list directory") from exc
        return "\n".join(lines) if lines else "(empty directory)"

    def read_file(self, raw: str) -> str:
        """Read one bounded UTF-8 regular file."""

        path = self.resolve_path(raw)
        data = self._read_bytes(path, self.policy.max_file_bytes)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AgentError("file is not valid UTF-8") from exc
        relative = path.relative_to(self.policy.root).as_posix()
        self._observed[relative] = hashlib.sha256(data).hexdigest()
        return text

    @staticmethod
    def _read_bytes(path: Path, limit: int) -> bytes:
        try:
            if not path.is_file():
                raise AgentError("path is not a regular file")
            # One extra byte distinguishes an exact fit from a truncated file.
            with path.open("rb") as source:
                data = source.read(limit + 1)
        except OSError as exc:
            raise AgentError("could not read file") from exc
        if len(data) > limit:
            raise AgentError(f"file exceeds {limit} bytes")
        return data

    def _current_bytes(self, path: Path, expected: str | None) -> bytes | None:
        """Verify the snapshot without updating it, including an absent target."""

        if not path.exists():
            if expected is not None:
                raise AgentError("file changed since it was read")
            if not path.parent.is_dir():
                raise AgentError("parent directory does not exist")
            return None
        if expected is None:
            raise AgentError("read the existing file before changing it")
        limit = max(self.policy.max_file_bytes, self.policy.max_write_bytes)
        data = self._read_bytes(path, limit)
        if hashlib.sha256(data).hexdigest() != expected:
            raise AgentError("file changed since it was read")
        return data

    def _prepare_change(self, action: ToolAction) -> _FileChange:
        if not self.policy.allow_writes:
            raise AgentError("writes are not enabled")
        editing = action.tool == "edit_file"
        args = action.arguments
        path = self.resolve_path(args["path"], must_exist=editing)
        relative = path.relative_to(self.policy.root).as_posix()
        expected = self._observed.get(relative)
        current = self._current_bytes(path, expected)
        text = args["new"] if editing else args["content"]
        if not isinstance(text, str):
            raise AgentError("replacement must be text")
        if editing:
            old = args["old"]
            if current is None or not isinstance(old, str) or not old:
                raise AgentError("old text must occur exactly once")
            original = current.decode("utf-8")
            # count() misses overlapping matches, e.g. "aa" in "aaa".
            start = original.find(old)
            if start == -1 or start != original.rfind(old):
                raise AgentError("old text must occur exactly once")
            text = original[:start] + text + original[start + len(old) :]
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise AgentError("replacement is not valid UTF-8") from exc
        if len(data) > self.policy.max_write_bytes:
            raise AgentError(f"write exceeds {self.policy.max_write_bytes} bytes")
        return _FileChange(relative, expected, data)

    def _commit(self, change: _FileChange, verb: str) -> str:
        # A path or its bytes may have changed while waiting for approval.
        path = self.resolve_path(change.relative, must_exist=False)
        self._current_bytes(path, change.expected)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary = Path(output.name)
                output.write(change.data)
                if change.expected is not None:
                    os.fchmod(output.fileno(), path.stat().st_mode & 0o777)
            os.replace(temporary, path)
        except OSError as exc:
            raise AgentError("could not replace file") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self._observed[change.relative] = hashlib.sha256(change.data).hexdigest()
        self._modified.add(change.relative)
        return f"{verb} {change.relative}"

    def write_file(self, raw: str, content: str) -> str:
        """Atomically create a file or replace one previously read unchanged."""

        action = ToolAction("write_file", {"path": raw, "content": content})
        return self._commit(self._prepare_change(action), "wrote")

    def edit_file(self, raw: str, old: str, new: str) -> str:
        """Replace one exact occurrence in a previously read unchanged file."""

        action = ToolAction("edit_file", {"path": raw, "old": old, "new": new})
        return self._commit(self._prepare_change(action), "edited")

    def _allowed_command(self, argv: list[str]) -> tuple[str, ...]:
        if not isinstance(argv, list) or not _valid_argv(argv):
            raise AgentError("argv must contain non-empty strings without NUL")
        command = tuple(argv)
        if command not in self.policy.allowed_commands:
            raise AgentError("command is not allowed")
        return command

    def run_command(self, argv: list[str]) -> str:
        """Run one exact allowed argument vector without a shell."""

        command = self._allowed_command(argv)
        try:
            completed = subprocess.run(
                command,
                cwd=self.policy.root,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.policy.command_timeout_seconds,
                check=False,
            )
            status = str(completed.returncode)
            output = completed.stdout + completed.stderr
        except subprocess.TimeoutExpired as exc:
            status = "timeout"
            # TimeoutExpired may carry partial bytes even in text mode.
            output = "".join(
                part.decode("utf-8", errors="replace")
                if isinstance(part, bytes)
                else part
                for part in (exc.stdout or "", exc.stderr or "")
            )
        except OSError as exc:
            raise AgentError(f"could not run command: {exc}") from exc
        return f"status: {status}\noutput:\n{output[:_MAX_COMMAND_OUTPUT_CHARS]}"

    def _new_call_id(self) -> str:
        while True:
            call_id = f"call-{self._next_call_number}"
            self._next_call_number += 1
            if self.receipt_store.get(call_id) is None:
                return call_id

    def execute(self, action: ToolAction, tool_call_id: str | None = None) -> str:
        """Return reads directly; preflight, approve and record each new effect."""

        try:
            if action.tool not in self.available_tools:
                raise AgentError(f"tool is not enabled: {action.tool}")
            if action.tool == "list_files":
                return self.list_files(action.arguments.get("path", "."))
            if action.tool == "read_file":
                return self.read_file(action.arguments["path"])

            if tool_call_id is not None:
                if not isinstance(tool_call_id, str) or not tool_call_id.strip():
                    raise AgentError("invalid tool call id")
                previous = self.receipt_store.get(tool_call_id)
                if previous is not None:
                    if (
                        previous.tool != action.tool
                        or previous.arguments != action.arguments
                    ):
                        raise AgentError(
                            "tool call id was already used for another action"
                        )
                    return previous.result

            args = action.arguments
            if action.tool == "run_command":
                self._allowed_command(args["argv"])
                change = None
            elif action.tool in {"write_file", "edit_file"}:
                change = self._prepare_change(action)
            else:
                raise AgentError(f"tool is not enabled: {action.tool}")

            if (
                self.confirm_tool is None
                or self.confirm_tool(deepcopy(action)) is not True
            ):
                raise AgentError("operator denied the tool action")

            call_id = tool_call_id or self._new_call_id()
            if change is not None:
                verb = "edited" if action.tool == "edit_file" else "wrote"
                result = self._commit(change, verb)
                artifacts = (change.relative,)
                state = "ok"
            else:
                result = self.run_command(args["argv"])
                artifacts = ()
                state = "ok" if result.startswith("status: 0\n") else "error"
            self.receipt_store.put(
                EffectReceipt(call_id, action.tool, args, state, result, artifacts)
            )
            return result
        except (AgentError, KeyError, TypeError) as exc:
            return f"error: {exc}"
