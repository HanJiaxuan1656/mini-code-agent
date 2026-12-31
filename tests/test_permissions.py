"""S13 离线回归。所有读写都使用临时目录，不访问项目中的真实配置。"""

import asyncio
import os
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from rich.console import Console

from mini_agent.agent.events import AgentEvents
from mini_agent.permissions.manager import PermissionManager
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.cli.display import TurnDisplay
from mini_agent.llm.schemas import ToolCall
from mini_agent.llm.usage import SessionUsage
from mini_agent.permissions.policy import evaluate_permission
from mini_agent.permissions.schemas import Action, Decision, PermissionRequest, ReadScope
from mini_agent.tools.exceptions import ToolPermissionError
from mini_agent.tools.read_file import ReadFileTool, read_file


ASK_CALL = ToolCall("config", "read_file", '{"path":"config.yaml"}')


@pytest.mark.parametrize("request_data", [
    PermissionRequest(Action.READ, ".ENV.local"),
    PermissionRequest(Action.READ, "backup/server.PEM"),
    PermissionRequest(Action.READ, "nested/.git/README.md"),
    PermissionRequest(Action.WRITE, ".env"),
    PermissionRequest(Action.EXECUTE),
    PermissionRequest(Action.READ),
    PermissionRequest(Action.READ, ".env.md"),
])


def test_denied_requests_have_no_target(tmp_path, request_data):
    """敏感文件、受保护目录和未开放的操作都不能得到执行目标。"""
    result = evaluate_permission(request_data, workspace=tmp_path)
    assert result.decision == Decision.DENY
    assert result.target is None


def test_write_requires_preview_even_for_readable_file(tmp_path):
    result = evaluate_permission(PermissionRequest(Action.WRITE, "main.py"), workspace=tmp_path)
    assert result.decision == Decision.ASK
    assert result.target == tmp_path.resolve() / "main.py"


def test_no_approval_without_interaction(tmp_path, monkeypatch):
    """两种入口均缺少授权时，文件即使存在，也不能读取正文。"""
    (tmp_path / "config.yaml").write_text("PRIVATE_MARKER", encoding="utf-8")
    reader = Mock(side_effect=AssertionError("未授权时不应调用底层读取函数"))
    monkeypatch.setattr("mini_agent.tools.read_file._read_checked_file", reader)

    with pytest.raises(ToolPermissionError, match="需要用户授权"):
        read_file("config.yaml", workspace=tmp_path)
    with pytest.raises(ToolPermissionError, match="敏感文件"):
        read_file(".env", workspace=tmp_path)
    message = asyncio.run(execute_tool_call(ASK_CALL, workspace=tmp_path))
    assert "未授权" in message["content"]
    reader.assert_not_called()


@pytest.mark.parametrize(("interactive", "answer", "approved"), [
    (True, " YES ", True),
    (True, "", False),
    (True, "n", False),
    (True, EOFError(), False),
    (False, "y", False),
])
def test_terminal_approval(tmp_path, monkeypatch, interactive, answer, approved):
    """只模拟终端输入，保留真实的权限判断、Rich 展示和工具执行流程。"""
    (tmp_path / "config.yaml").write_text("授权后可见", encoding="utf-8")
    output = StringIO()
    display = TurnDisplay(Console(file=output, width=200, force_terminal=True, color_system=None), SessionUsage(), verbose=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: interactive)
    prompt = Mock(side_effect=[answer])
    monkeypatch.setattr("mini_agent.cli.input.TerminalInput.read_approval", prompt)

    message = asyncio.run(execute_tool_call(ASK_CALL, workspace=tmp_path, events=display))
    assert message["tool_call_id"] == ASK_CALL.id
    if interactive:
        prompt.assert_called_once()
        assert "实际目标" in output.getvalue()
        assert "发送给模型服务" in output.getvalue()
    else:
        # 即使管道里的下一行恰好为 y，也不能消费它作为用户授权。
        prompt.assert_not_called()

    if approved:
        assert message["content"] == "授权后可见"
    else:
        assert "未授权" in message["content"]
        assert "Read(config.yaml)" not in output.getvalue()


def _link_directory(link: Path, target: Path) -> None:
    """Windows 使用目录联接，避免要求本机有创建符号链接的特权。"""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize(("destination", "reason"), [
    ("outside", "工作区以外"),
    ("project/.git", "受保护的目录"),
])
def test_directory_alias_checks_real_target(tmp_path, destination, reason):
    """原始路径 docs/note.md 可以自动放行，但实际目录仍必须满足两层限制。"""
    workspace = tmp_path / "project"
    workspace.mkdir()
    folder = tmp_path / destination
    folder.mkdir()
    (folder / "note.md").write_text("禁止读取", encoding="utf-8")
    _link_directory(workspace / "docs", folder)
    with pytest.raises(ToolPermissionError, match=reason):
        read_file("docs/note.md", workspace=workspace)


@pytest.mark.parametrize("tool", ["read_file", "grep"])
def test_swapped_target_requires_new_approval(tmp_path, monkeypatch, tool):
    """两个目标都属于 ASK。只比较决策会漏掉路径变化，旧授权不能继续使用。"""
    first, second = tmp_path / "first", tmp_path / "second"
    for folder in (first, second):
        folder.mkdir()
        (folder / "config.yaml").write_text(folder.name, encoding="utf-8")
    link = tmp_path / "current"
    _link_directory(link, first)

    def switch_directory(request, result):
        assert result.target == (first / "config.yaml").resolve()
        # 仅移除本测试在临时目录创建的联接，保留两个真实目录与文件。
        if link.is_junction():
            link.rmdir()
        else:
            link.unlink()
        _link_directory(link, second)
        return ReadScope.SESSION

    events = Mock(spec=AgentEvents)
    events.confirm_permission.side_effect = switch_directory
    execute = Mock()
    if tool == "read_file":
        monkeypatch.setattr(ReadFileTool, "execute", execute)
        call = ToolCall("swap", tool, '{"path":"current/config.yaml"}')
    else:
        monkeypatch.setattr("mini_agent.tools.grep.iter_checked_lines", execute)
        call = ToolCall("swap", tool, '{"path":"current/config.yaml","pattern":"second"}')
    message = asyncio.run(execute_tool_call(call, workspace=tmp_path, events=events))
    assert "授权期间目标或权限发生变化" in message["content"]
    events.confirm_permission.assert_called_once()
    if tool == "read_file":
        events.on_tool_started.assert_not_called()
    execute.assert_not_called()


def test_cached_read_rechecks_alias_and_policy(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for folder in (first, second):
        folder.mkdir()
        (folder / "config.yaml").write_text(folder.name, encoding="utf-8")
    link = tmp_path / "current"
    _link_directory(link, first)
    permissions = PermissionManager()
    events = Mock(spec=AgentEvents)
    events.confirm_permission.side_effect = [ReadScope.SESSION, None, None]

    def read(name):
        call = ToolCall("read", "read_file", '{"path":"' + name + '/config.yaml"}')
        return asyncio.run(execute_tool_call(
            call, workspace=tmp_path, events=events, permissions=permissions,
        ))["content"]

    assert read("current") == read("current") == "first"
    assert "未授权" in read("first")
    if link.is_junction():
        link.rmdir()
    else:
        link.unlink()
    _link_directory(link, second)
    assert "未授权" in read("current")
    assert events.confirm_permission.call_count == 3


def test_grep_rechecks_directory_after_batch_approval(tmp_path, monkeypatch):
    """授权期间原目录变成指向另一个目录的联接，不能沿用旧授权读取新目标。"""
    root = tmp_path / "workspace"
    original = root / "docs"
    original.mkdir(parents=True)
    (original / "note.txt").write_text("needle", encoding="utf-8")
    other = root / "other"

    def approve(*, pattern, targets):
        assert targets == ((original / "note.txt").resolve(),)
        original.rename(other)
        _link_directory(original, other)
        return ReadScope.SESSION

    events = Mock(spec=AgentEvents)
    events.confirm_batch_read.side_effect = approve
    reader = Mock()
    monkeypatch.setattr("mini_agent.tools.grep.iter_checked_lines", reader)
    call = ToolCall("batch", "grep", '{"pattern":"needle"}')
    message = asyncio.run(execute_tool_call(call, workspace=root, events=events))
    events.confirm_batch_read.assert_called_once()
    reader.assert_not_called()
    assert "跳过 1" in message["content"]
