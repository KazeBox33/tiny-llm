"""Week 4 Day 3: check state on both sides of the approval boundary."""

import subprocess
from unittest.mock import Mock

import pytest

from tiny_llm.agent import AgentError, ReceiptStore, ToolAction, ToolPolicy, Workspace

WRITE = ToolAction("write_file", {"path": "note", "content": "new"})


@pytest.mark.parametrize("confirm", [None, lambda _: 1, lambda _: "yes"])
def test_only_explicit_true_permits_a_write(tmp_path, confirm):
    ws = Workspace(ToolPolicy(tmp_path, allow_writes=True), confirm)
    assert "operator denied" in ws.execute(WRITE, "request")
    assert not (tmp_path / "note").exists()
    assert ws.receipt_store.get("request") is None


def test_preflight_checks_match_and_final_bytes_before_asking(tmp_path):
    source = tmp_path / "note"
    source.write_bytes(b"aaa")
    approve = Mock(return_value=True)
    ws = Workspace(ToolPolicy(tmp_path, allow_writes=True, max_write_bytes=4), approve)
    ws.read_file("note")
    for old in ("", "missing", "a", "aa", None):
        edit = ToolAction("edit_file", {"path": "note", "old": old, "new": "b"})
        assert "exactly once" in ws.execute(edit)
    oversized = ToolAction(
        "edit_file", {"path": "note", "old": "aaa", "new": "\u4f60\u597d"}
    )
    assert "exceeds 4 bytes" in ws.execute(oversized)
    approve.assert_not_called()
    assert source.read_bytes() == b"aaa"


@pytest.mark.parametrize("existed", [False, True])
def test_approval_cannot_turn_a_create_into_an_overwrite_or_reverse(tmp_path, existed):
    note = tmp_path / "note"

    def confirm(_action):
        if existed:
            note.unlink()
        else:
            note.write_bytes(b"someone else's work")
        return True

    ws = Workspace(ToolPolicy(tmp_path, allow_writes=True), confirm)
    if existed:
        note.write_bytes(b"old")
        ws.read_file("note")
    assert ws.execute(WRITE, "race").startswith("error:")
    assert ws.modified_files == ()
    assert ws.receipt_store.get("race") is None
    if existed:
        assert not note.exists()
    else:
        assert note.read_bytes() == b"someone else's work"


def test_failed_replace_cleans_up_temporary_file(tmp_path, monkeypatch):
    note = tmp_path / "note"
    note.write_bytes(b"original")
    ws = Workspace(ToolPolicy(tmp_path, allow_writes=True), lambda _: True)
    ws.read_file("note")
    monkeypatch.setattr(
        "tiny_llm.agent.workspace.os.replace", Mock(side_effect=OSError)
    )
    assert "could not replace" in ws.execute(WRITE, "failed")
    assert list(tmp_path.iterdir()) == [note]
    assert note.read_bytes() == b"original"
    assert ws.modified_files == ()
    assert ws.receipt_store.get("failed") is None


def test_timeout_preserves_bounded_output_and_exact_command(tmp_path, monkeypatch):
    command = ("validator", "--focused")
    policy = ToolPolicy(
        tmp_path, allowed_commands=(command,), command_timeout_seconds=2
    )
    approve = Mock(return_value=True)
    ws = Workspace(policy, approve)
    runner = Mock(
        side_effect=subprocess.TimeoutExpired(
            command, 2, output=b"partial\n", stderr=b"x" * 17000
        )
    )
    monkeypatch.setattr("tiny_llm.agent.workspace.subprocess.run", runner)
    assert "not allowed" in ws.execute(
        ToolAction("run_command", {"argv": ["validator"]})
    )
    action = ToolAction("run_command", {"argv": list(command)})
    result = ws.execute(action, "check")
    approve.assert_called_once_with(action)
    assert runner.call_args.args == (command,)
    assert runner.call_args.kwargs["shell"] is False
    assert runner.call_args.kwargs["cwd"] == policy.root
    assert runner.call_args.kwargs["timeout"] == 2
    assert result.startswith("status: timeout\noutput:\npartial\n")
    assert len(result.split("output:\n")[1]) == 16_000
    assert ws.receipt_store.get("check").exit_state == "error"


def test_retry_after_reopen_needs_no_approval_or_second_write(tmp_path):
    policy = ToolPolicy(tmp_path, allow_writes=True)
    log = tmp_path / "receipts.jsonl"
    first = Workspace(policy, lambda _: True, ReceiptStore(log))
    assert first.execute(WRITE) == "wrote note"
    (tmp_path / "note").write_bytes(b"changed later")
    reopened = Workspace(policy, None, ReceiptStore(log))
    assert reopened.execute(WRITE, "call-1") == "wrote note"
    assert (tmp_path / "note").read_bytes() == b"changed later"
    assert reopened.modified_files == ()
    assert len(log.read_text().splitlines()) == 1


def test_receipt_arguments_are_snapshots_and_ids_cannot_conflict(tmp_path):
    ws = Workspace(ToolPolicy(tmp_path, allow_writes=True), lambda _: True)
    ws.execute(WRITE, "first")
    receipt = ws.receipt_store.get("first")
    receipt.arguments["content"] = "changed"
    assert ws.receipt_store.get("first").arguments == WRITE.arguments
    with pytest.raises(AgentError, match="different receipt"):
        ws.receipt_store.put(receipt)
