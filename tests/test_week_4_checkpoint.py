"""Checkpoint boundary regressions beyond the refreshed course tests."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from tiny_llm.agent import (
    AgentError,
    AgentLimits,
    ModelCheckpoint,
    ToolPolicy,
    Workspace,
    create_checkpoint,
    resume_agent,
    run_to_checkpoint,
)

LIST = '{"tool":"list_files"}'
READ = '{"tool":"read_file","path":"note"}'
EDIT = '{"tool":"edit_file","path":"note","old":"one","new":"two"}'


@pytest.mark.parametrize(
    "args",
    [
        (True, 0, (), (0,)),
        (2, -1, (), (0,)),
        (2, 0, (False,), (1,)),
        (2, 0, (1,), (True,)),
        (2, 0, (), ()),
    ],
)
def test_reject_invalid_snapshot_metadata(args):
    with pytest.raises(AgentError):
        ModelCheckpoint(*args)


def test_checkpoint_support_checked_before_executing_a_write(tmp_path):
    confirm = Mock(return_value=True)
    workspace = Workspace(ToolPolicy(tmp_path, allow_writes=True), confirm)
    generate = Mock(
        spec=[], return_value='{"tool":"write_file","path":"note","content":"x"}'
    )
    with pytest.raises(AgentError, match="does not support checkpoints"):
        run_to_checkpoint("create", generate, workspace)
    confirm.assert_not_called()
    assert not (tmp_path / "note").exists()


def test_parse_errors_do_not_count_but_a_failed_tool_has_an_observation(tmp_path):
    generate = Mock(side_effect=["bad json", READ])
    generate.save_checkpoint.return_value = ModelCheckpoint(6, 2, (10,), (1,))
    checkpoint = run_to_checkpoint("read", generate, Workspace(ToolPolicy(tmp_path)))
    assert checkpoint.messages[3][1].startswith("Tool result:\nerror:")
    assert checkpoint.messages[4] == ("assistant", READ)
    assert checkpoint.messages[5][1].startswith("Tool result:\nerror:")
    assert generate.call_count == 2
    generate.save_checkpoint.assert_called_once()


def test_budget_exhaustion_cannot_save_a_partial_checkpoint(tmp_path):
    generate = Mock(return_value=LIST)
    with pytest.raises(AgentError, match="ended before checkpoint: step_limit"):
        run_to_checkpoint(
            "inspect",
            generate,
            Workspace(ToolPolicy(tmp_path)),
            2,
            AgentLimits(max_steps=1),
        )
    generate.save_checkpoint.assert_not_called()


def test_invalid_model_snapshot_rejected_at_save(tmp_path):
    generate = Mock(return_value=LIST)
    generate.save_checkpoint.return_value = None
    with pytest.raises(AgentError, match="model checkpoint"):
        run_to_checkpoint("inspect", generate, Workspace(ToolPolicy(tmp_path)))


def test_failed_validation_never_touches_fresh_generator(tmp_path):
    model = ModelCheckpoint(1, 0, (1,), (1,))
    checkpoint = create_checkpoint("read", [{"role": "user", "content": "read"}], model)
    fresh = Mock()
    with pytest.raises(AgentError, match="identity"):
        resume_agent(
            replace(checkpoint, task="edit"), fresh, Workspace(ToolPolicy(tmp_path))
        )
    fresh.restore_checkpoint.assert_not_called()
    fresh.assert_not_called()


def test_resume_continues_with_new_tool_without_replaying_prior_edit(tmp_path):
    note = tmp_path / "note"
    note.write_text("one", encoding="utf-8")
    confirm = Mock(return_value=True)
    workspace = Workspace(ToolPolicy(tmp_path, allow_writes=True), confirm)
    first = Mock(side_effect=[READ, EDIT])
    first.save_checkpoint.return_value = ModelCheckpoint(6, 2, (3, 4), (2, 2))
    checkpoint = run_to_checkpoint("edit and check", first, workspace, 2)

    fresh = Mock(side_effect=[READ, '{"final":"verified"}'])
    result = resume_agent(checkpoint, fresh, workspace)
    fresh.restore_checkpoint.assert_called_once_with(checkpoint.model)
    prefix = fresh.call_args_list[0].args[0]
    assert prefix == first.save_checkpoint.call_args.args[0]
    assert prefix[-1]["content"] == "Tool result:\nedited note"
    assert result.completed and result.final == "verified"
    assert [event.response for event in result.events] == [READ, '{"final":"verified"}']
    assert result.events[0].result == "two"
    confirm.assert_called_once()
    assert workspace.receipt_store.get("call-1").tool == "edit_file"
    assert workspace.receipt_store.get("call-2") is None
