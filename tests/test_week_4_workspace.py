"""Read-only workspace regressions outside the refreshed course checkpoint."""

import os

import pytest

from tiny_llm.agent import AgentError, ToolPolicy, Workspace, run_agent


def test_policy_rejects_file_and_symlink_roots(tmp_path):
    file = tmp_path / "file"
    file.touch()
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    for root in (file, link):
        with pytest.raises(ValueError):
            ToolPolicy(root)


def test_missing_leaf_does_not_relax_parent_checks(tmp_path):
    workspace = Workspace(ToolPolicy(tmp_path))
    (tmp_path / "src").mkdir()
    (tmp_path / "alias").symlink_to("src", target_is_directory=True)
    assert workspace.resolve_path("src/new", must_exist=False) == (
        workspace.policy.root / "src/new"
    )
    for path in ("alias/new", "src/.ssh/new", "src/../new", " ", "bad\0name"):
        with pytest.raises(AgentError):
            workspace.resolve_path(path, must_exist=False)


def test_listing_and_direct_reads_agree_on_hidden_entries(tmp_path):
    workspace = Workspace(ToolPolicy(tmp_path, max_list_entries=1))
    folder = tmp_path / "src"
    folder.mkdir()
    for name in (".ENV.local", "cert.PEM", "id_ed25519", "private.key", "credentials"):
        (folder / name).touch()
    (folder / "alias").symlink_to("missing")
    os.mkfifo(folder / "pipe")
    assert workspace.list_files("src") == "(empty directory)"
    for entry in folder.iterdir():
        with pytest.raises(AgentError):
            workspace.read_file(f"src/{entry.name}")
    (folder / "visible.txt").touch()
    assert workspace.list_files("src") == "file src/visible.txt"


def test_read_counts_utf8_bytes_and_preserves_line_endings(tmp_path):
    content = "\u4f60\u597d\r\n"
    (tmp_path / "text").write_bytes(content.encode("utf-8"))
    assert Workspace(ToolPolicy(tmp_path, max_file_bytes=8)).read_file("text") == content
    with pytest.raises(AgentError, match="exceeds 7 bytes"):
        Workspace(ToolPolicy(tmp_path, max_file_bytes=7)).read_file("text")


def test_agent_can_correct_a_failed_read(tmp_path):
    (tmp_path / "note").write_text("hello", encoding="utf-8")
    replies = iter([
        '{"tool":"read_file","path":"missing"}',
        '{"tool":"read_file","path":"note"}',
        '{"final":"hello"}',
    ])
    observations = []

    def generate(messages):
        observations.append(messages[-1]["content"])
        return next(replies)

    run = run_agent("inspect", generate, Workspace(ToolPolicy(tmp_path)))
    assert run.completed and run.final == "hello" and run.modified_files == ()
    assert run.events[0].result.startswith("error:")
    assert observations[1:] == [
        f"Tool result:\n{run.events[0].result}",
        "Tool result:\nhello",
    ]
