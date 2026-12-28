"""S15 在临时工作区验证预览、写入和单步撤销。"""

import os
from unittest.mock import patch

import pytest

from mini_agent.changes.manager import ChangeManager
from mini_agent.changes.snapshot import MAX_SNAPSHOT_BYTES
from mini_agent.tools.exceptions import ToolExecutionError, ToolPermissionError


@pytest.fixture
def manager(tmp_path):
    return ChangeManager(tmp_path)


def prepare(manager, content, name="main.py"):
    return manager.prepare(
        request_path=name,
        target=manager.workspace / name,
        build_content=lambda _: content,
    )


def test_preview_edit_and_restore_original_bytes(manager):
    path = manager.workspace / "main.py"
    original = b"# test\r\nx = 1"
    path.write_bytes(original)
    change = manager.prepare(
        request_path=path.name,
        target=path,
        build_content=lambda old: old.content.replace(b"1", b"2"),
    )
    assert path.read_bytes() == original
    assert "--- a/main.py\n+++ b/main.py\n" in change.diff
    assert "-x = 1\n\\ No newline at end of file\n+x = 2\n" in change.diff
    manager.apply(change)
    assert path.read_bytes() == b"# test\r\nx = 2"
    manager.undo()
    assert path.read_bytes() == original
    with pytest.raises(ToolExecutionError, match="没有可以撤销"):
        manager.undo()


@pytest.mark.parametrize("content", [b"", b"pass\n"])
def test_undo_creation_removes_file(manager, content):
    path = manager.workspace / "main.py"
    change = prepare(manager, content)
    assert not path.exists()
    marker = "--- /dev/null" if content else "新建空文件"
    assert marker in change.diff
    manager.apply(change)
    assert path.read_bytes() == content
    manager.undo()
    assert not path.exists()


def test_only_latest_success_can_be_undone(manager):
    manager.apply(prepare(manager, b""))
    manager.apply(prepare(manager, b"edit"))
    manager.undo()
    assert (manager.workspace / "main.py").read_bytes() == b""
    with pytest.raises(ToolExecutionError):
        manager.undo()


@pytest.mark.parametrize("before,after,reason", [
    (b"a", b"a", "没有变化"),
    (b"\xff", b"b", "UTF-8"),
    (b"a", b"\xff", "UTF-8"),
    (b"a" * (MAX_SNAPSHOT_BYTES + 1), b"b", "1 MiB"),
    (b"a", b"b" * (MAX_SNAPSHOT_BYTES + 1), "1 MiB"),
], ids=["unchanged", "bad-old", "bad-new", "large-old", "large-new"])
def test_rejected_preview_keeps_original(manager, before, after, reason):
    path = manager.workspace / "main.py"
    path.write_bytes(before)
    with pytest.raises(ToolExecutionError, match=reason):
        prepare(manager, after)
    assert path.read_bytes() == before


def test_conflicting_creation_keeps_previous_undo(manager):
    manager.apply(prepare(manager, b"first", "first.py"))
    change = prepare(manager, b"agent")
    path = manager.workspace / "main.py"
    path.write_bytes(b"")
    with pytest.raises(ToolExecutionError, match="状态"):
        manager.apply(change)
    manager.undo()
    assert not (manager.workspace / "first.py").exists()
    assert path.read_bytes() == b""


def test_undo_conflict_preserves_user_edit_and_record(manager):
    path = manager.workspace / "main.py"
    manager.apply(prepare(manager, b"agent"))
    path.write_bytes(b"local")
    with pytest.raises(ToolExecutionError, match="状态"):
        manager.undo()
    assert path.read_bytes() == b"local"
    path.write_bytes(b"agent")
    manager.undo()
    assert not path.exists()


@pytest.mark.parametrize("when", ["preview", "temp", "replace"])
def test_failed_replace_leaves_no_temp_file(manager, when):
    path = manager.workspace / "main.py"
    path.write_bytes(b"old")
    change = prepare(manager, b"new")
    if when == "preview":
        path.write_bytes(b"usr")
        failure = patch("mini_agent.changes.manager.os.replace", side_effect=AssertionError)
    elif when == "temp":
        # 在临时文件写完、最终复查前模拟用户保存。
        failure = patch("mini_agent.changes.manager.shutil.copymode",
                        side_effect=lambda *_: path.write_bytes(b"usr"))
    else:
        failure = patch("mini_agent.changes.manager.os.replace", side_effect=OSError)
    with failure, pytest.raises(ToolExecutionError):
        manager.apply(change)
    assert path.read_bytes() == (b"old" if when == "replace" else b"usr")
    assert not list(manager.workspace.glob(".mini-agent-*.tmp"))


@pytest.mark.parametrize("undo", [False, True])
def test_parent_redirected_to_equal_content(manager, undo):
    root = manager.workspace
    current = root / "current"
    other = root / "other"
    current.mkdir()
    other.mkdir()
    (current / "a.py").write_bytes(b"old")
    change = prepare(manager, b"new", "current/a.py")
    if undo:
        manager.apply(change)
    expected = b"new" if undo else b"old"
    (other / "a.py").write_bytes(expected)
    current.rename(root / "original")
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(other), str(current))
    else:
        current.symlink_to(other, target_is_directory=True)
    with pytest.raises(ToolPermissionError, match="路径"):
        if undo:
            manager.undo()
        else:
            manager.apply(change)
    assert (other / "a.py").read_bytes() == expected
    assert (root / "original/a.py").read_bytes() == expected
