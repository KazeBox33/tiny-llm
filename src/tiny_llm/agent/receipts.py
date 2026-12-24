"""Week 4, Day 3: single-process effect receipts with optional JSONL storage."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .protocol import AgentError


@dataclass(frozen=True)
class EffectReceipt:
    """One completed tool call and its observable outcome."""

    tool_call_id: str
    tool: str
    arguments: dict[str, Any]
    exit_state: str
    result: str
    changed_artifacts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not all(
            isinstance(s, str) and s.strip() for s in (self.tool_call_id, self.tool)
        ):
            raise ValueError("receipt call id and tool must be non-empty strings")
        if self.exit_state not in ("ok", "error") or not isinstance(self.result, str):
            raise ValueError("invalid receipt outcome")
        if not isinstance(self.arguments, dict) or not all(
            isinstance(key, str) for key in self.arguments
        ):
            raise ValueError("receipt arguments must be an object with string keys")
        if not isinstance(self.changed_artifacts, (tuple, list)) or not all(
            isinstance(path, str) and path for path in self.changed_artifacts
        ):
            raise ValueError("invalid receipt artifacts")
        # A frozen dataclass alone would still share the caller's mutable argv.
        object.__setattr__(self, "arguments", deepcopy(self.arguments))
        object.__setattr__(self, "changed_artifacts", tuple(self.changed_artifacts))

    @property
    def receipt_id(self) -> str:
        """Return the digest of the canonical receipt payload."""

        data = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Convert the receipt to its JSON-compatible representation."""

        return {
            **asdict(self),
            "changed_artifacts": list(self.changed_artifacts),
            "receipt_id": self.receipt_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EffectReceipt:
        """Parse and verify one persisted receipt."""

        if not isinstance(payload, dict) or "changed_artifacts" not in payload:
            raise AgentError("receipt is malformed")
        fields = payload.copy()
        try:
            expected = fields.pop("receipt_id")
            receipt = cls(**fields)
        except (KeyError, TypeError, ValueError) as exc:
            raise AgentError("receipt is malformed") from exc
        if receipt.receipt_id != expected:
            raise AgentError("receipt digest does not match its contents")
        return receipt


@dataclass
class ReceiptStore:
    """Keep receipts in memory and optionally append them to one JSONL file."""

    path: Path | None = None
    _by_call: dict[str, EffectReceipt] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.path is None:
            return
        self.path = Path(self.path)
        if not self.path.exists():
            return
        try:
            with self.path.open(encoding="utf-8") as log:
                for line in log:
                    receipt = EffectReceipt.from_dict(json.loads(line))
                    self._record(receipt, append=False)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise AgentError("could not load receipt log") from exc

    def _record(self, receipt: EffectReceipt, *, append: bool) -> None:
        """Index a new call without re-appending records read from disk."""

        previous = self._by_call.get(receipt.tool_call_id)
        if previous is not None:
            if previous != receipt:
                raise AgentError("tool call id already has a different receipt")
            return
        if append and self.path is not None:
            try:
                with self.path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(receipt.to_dict(), sort_keys=True) + "\n")
            except OSError as exc:
                raise AgentError("could not append receipt log") from exc
        self._by_call[receipt.tool_call_id] = deepcopy(receipt)

    def put(self, receipt: EffectReceipt) -> EffectReceipt:
        """Record one call id once; identical retries are idempotent."""

        self._record(receipt, append=True)
        return receipt

    def get(self, tool_call_id: str) -> EffectReceipt | None:
        """Return a receipt by tool call id, if present."""

        return deepcopy(self._by_call.get(tool_call_id))
