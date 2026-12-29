"""S16 在临时工作区验证写入工具与 Diff 审批，不访问模型服务。"""
import asyncio
import json
import sys
from io import StringIO
from unittest.mock import Mock

import pytest
from rich.console import Console

from mini_agent.agent.events import AgentEvents
from mini_agent.permissions.schemas import ReadScope
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.changes.manager import ChangeManager
from mini_agent.cli.display import TurnDisplay
from mini_agent.llm.schemas import ToolCall
from mini_agent.llm.usage import SessionUsage
from mini_agent.tools.definitions import TOOL_DEFINITIONS


def invoke(root, events=None, *, name="write_file", path="main.py", **args):
    call = ToolCall("change", name, json.dumps({"path": path, **args}))
    result = asyncio.run(execute_tool_call(
        call, workspace=root, changes=ChangeManager(root), events=events,
    ))
    assert result["role"] == "tool" and result["tool_call_id"] == call.id
    return result["content"]


def test_write_schemas_hide_runtime_state():
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in TOOL_DEFINITIONS}
    for name, keys in [
        ("write_file", {"path", "content"}),
        ("edit_file", {"path", "old_string", "new_string"}),
    ]:
        assert set(schemas[name]["properties"]) == set(schemas[name]["required"]) == keys
        assert schemas[name]["additionalProperties"] is False


@pytest.mark.parametrize("filename", [".env", ".git/config", "../outside.py"])
def test_denied_before_preview(tmp_path, filename):
    events = Mock(spec=AgentEvents)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / ".git").mkdir()
    path = root / filename
    path.write_bytes(b"private")
    result = invoke(root, events, path=filename, content="new")
    assert "禁止" in result and path.read_bytes() == b"private"
    events.confirm_permission.assert_not_called()
    events.confirm_file_change.assert_not_called()


@pytest.mark.parametrize("read,write", [(False, True), (True, False), (True, True)])
def test_read_and_diff_approvals_are_independent(tmp_path, read, write):
    path = tmp_path / "config.yaml"
    path.write_bytes(b"old")
    events = Mock(spec=AgentEvents)
    events.confirm_permission.return_value = ReadScope.ONCE if read else None
    events.confirm_file_change.return_value = write
    result = invoke(tmp_path, events, path=path.name, content="new")
    events.confirm_permission.assert_called_once()
    assert events.confirm_file_change.call_count == int(read)
    assert ("已成功" in result) == (read and write)
    assert path.read_bytes() == (b"new" if read and write else b"old")


def test_no_events_never_overwrites(tmp_path):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    assert "未授权" in invoke(tmp_path, content="new")
    assert path.read_bytes() == b"old"


@pytest.mark.parametrize("old,new,reason", [
    ("aa", "x", "多处"), ("z", "x", "未找到"), ("aaa", "aaa", "不能相同"),
])
def test_rejected_edit_never_prompts(tmp_path, old, new, reason):
    path = tmp_path / "main.py"
    path.write_bytes(b"aaa")
    events = Mock(spec=AgentEvents)
    result = invoke(tmp_path, events, name="edit_file", old_string=old, new_string=new)
    assert reason in result and path.read_bytes() == b"aaa"
    events.confirm_file_change.assert_not_called()


@pytest.mark.parametrize("replacement,expected", [("x\ny", b"x\r\ny\r\n"), ("", b"\r\n")])
def test_unique_edit_preserves_crlf_and_allows_deletion(tmp_path, replacement, expected):
    path = tmp_path / "main.py"
    path.write_bytes(b"a\r\nb\r\n")
    events = Mock(spec=AgentEvents)
    events.confirm_file_change.return_value = True
    result = invoke(tmp_path, events, name="edit_file", old_string="a\nb", new_string=replacement)
    assert "已成功修改" in result and path.read_bytes() == expected
    events.confirm_permission.assert_not_called()
    events.confirm_file_change.assert_called_once()
    assert events.confirm_file_change.call_args.args[0].after.content == expected


def test_external_edit_during_approval_wins(tmp_path):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")

    def confirm(change):
        assert path.read_bytes() == b"old" and "+new" in change.diff
        path.write_bytes(b"usr")
        return True

    events = Mock(spec=AgentEvents)
    events.confirm_file_change.side_effect = confirm
    assert "状态已发生变化" in invoke(tmp_path, events, content="new")
    assert path.read_bytes() == b"usr"


@pytest.mark.parametrize("stdin,terminal,answer,approved", [
    (False, True, "yes", False), (True, False, "yes", False),
    (True, True, "", False), (True, True, " YES ", True),
])
def test_terminal_requires_visible_diff_and_explicit_yes(
    tmp_path, monkeypatch, stdin, terminal, answer, approved,
):
    output = StringIO()
    console = Console(file=output, force_terminal=terminal, color_system=None, width=160)
    display = TurnDisplay(console, SessionUsage(), verbose=False)
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: stdin))
    prompt = Mock(return_value=answer)
    monkeypatch.setattr("builtins.input", prompt)
    content = "[red]demo[/red]\x1b[2J"
    invoke(tmp_path, display, content=content)
    assert (tmp_path / "main.py").exists() == approved
    if stdin and terminal:
        text = output.getvalue()
        assert text.index(r"+[red]demo[/red]\x1b[2J") < text.index("是否应用")
        assert "\x1b[2J" not in text
    else:
        prompt.assert_not_called()
