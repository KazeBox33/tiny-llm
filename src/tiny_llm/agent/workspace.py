"""Week 4, Day 2: inspect a bounded, read-only workspace."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISDIR, S_ISREG

from .protocol import AgentError, ToolAction
from .receipts import ReceiptStore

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
        for limit in (self.max_file_bytes, self.max_list_entries):
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError("workspace limits must be positive integers")

        root = Path(self.root)
        if root.is_symlink():
            raise ValueError("workspace root must not be a symlink")
        if not root.is_dir():
            raise ValueError("workspace root must be an existing directory")
        object.__setattr__(self, "root", root.resolve())


@dataclass
class Workspace:
    """Expose read-only tools for a trusted local project, not a sandbox."""

    policy: ToolPolicy
    confirm_tool: Callable[[ToolAction], bool | ApprovalDecision] | None = None
    receipt_store: ReceiptStore = field(default_factory=ReceiptStore)
    _observed: dict[str, str] = field(default_factory=dict, init=False)
    _modified: set[str] = field(default_factory=set, init=False)
    _next_call_number: int = field(default=1, init=False)

    @property
    def available_tools(self) -> frozenset[str]:
        """Return only the tools enabled by this policy."""

        return frozenset({"list_files", "read_file"})

    @property
    def modified_files(self) -> tuple[str, ...]:
        """Return the files changed by this workspace in sorted order."""

        return ()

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
        limit = self.policy.max_file_bytes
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
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AgentError("file is not valid UTF-8") from exc

    def write_file(self, raw: str, content: str) -> str:
        """Atomically create a file or replace one previously read unchanged."""

        pass

    def edit_file(self, raw: str, old: str, new: str) -> str:
        """Replace one exact occurrence in a previously read unchanged file."""

        pass

    def run_command(self, argv: list[str]) -> str:
        """Run one exact allowed argument vector without a shell."""

        pass

    def execute(self, action: ToolAction, tool_call_id: str | None = None) -> str:
        """Return a tool observation, including recoverable workspace errors."""

        try:
            if action.tool == "list_files":
                return self.list_files(action.arguments.get("path", "."))
            if action.tool == "read_file":
                return self.read_file(action.arguments["path"])
            raise AgentError(f"tool is not enabled: {action.tool}")
        except AgentError as exc:
            return f"error: {exc}"
