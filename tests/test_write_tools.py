"""S16 在临时工作区验证写入工具与 Diff 审批，不访问模型服务。"""
import asyncio
import json
import sys
from io import StringIO
from unittest.mock import Mock

import pytest
from rich.console import Console

from mini_agent.agent.events import AgentEvents
from mini_agent.agent.state import TurnState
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
        ("multi_edit", {"path", "edits"}),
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


def test_empty_write_explicitly_reports_file_still_exists(tmp_path):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    events = Mock(spec=AgentEvents)
    events.confirm_file_change.return_value = True
    result = invoke(tmp_path, events, content="")
    assert "清空不是删除" in result and path.read_bytes() == b""


@pytest.mark.parametrize("count", [0, 21])
def test_multi_edit_validates_batch_size_before_approval(tmp_path, count):
    events = Mock(spec=AgentEvents)
    result = invoke(tmp_path, events, name="multi_edit", edits=[{"old_string": "a", "new_string": "b"}] * count)
    assert "参数错误" in result
    events.on_tool_started.assert_not_called()
    events.confirm_file_change.assert_not_called()


def test_multi_edit_sequential_single_diff_version_and_undo(tmp_path):
    path = tmp_path / "config.yaml"
    original = b"old: true\r\n"
    path.write_bytes(original)
    changes, state = ChangeManager(tmp_path), TurnState()
    events = Mock(spec=AgentEvents)
    events.confirm_permission.return_value = ReadScope.ONCE

    def approve(change):
        assert path.read_bytes() == original
        assert "-old: true" in change.diff and "+new: true" in change.diff
        assert "temporary" not in change.diff
        return True

    events.confirm_file_change.side_effect = approve
    edits = [{"old_string": "old: true\n", "new_string": "temporary"},
             {"old_string": "temporary", "new_string": "new: true\n"}]
    call = ToolCall("batch", "multi_edit", json.dumps({"path": path.name, "edits": edits}))
    result = asyncio.run(execute_tool_call(
        call, workspace=tmp_path, events=events, changes=changes, state=state,
    ))
    assert "已成功修改" in result["content"] and result["tool_call_id"] == "batch"
    assert path.read_bytes() == b"new: true\r\n" and state.verification.change_version == 1
    events.confirm_permission.assert_called_once()
    events.confirm_file_change.assert_called_once()
    changes.undo()
    assert path.read_bytes() == original


@pytest.mark.parametrize("last,reason", [
    ({"old_string": "x", "new_string": "y"}, "未找到"),
    ({"old_string": "aa", "new_string": "b"}, "多处匹配"),
    ({"old_string": "aaa", "new_string": "aaa"}, "不能相同"),
    ({"old_string": "aaa", "new_string": "old"}, "没有变化"),
    ({"old_string": "aaa", "new_string": "", "path": "other.py"}, "额外参数"),
])
def test_multi_edit_never_applies_a_prefix(tmp_path, last, reason):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    events = Mock(spec=AgentEvents)
    edits = [{"old_string": "old", "new_string": "aaa"}, last]
    result = invoke(tmp_path, events, name="multi_edit", edits=edits)
    assert reason in result and path.read_bytes() == b"old"
    if reason in ("未找到", "多处匹配", "不能相同"):
        assert "第 2 项" in result
    events.confirm_file_change.assert_not_called()


@pytest.mark.parametrize("conflict", [False, True])
def test_multi_edit_rejection_or_conflict_preserves_previous_undo(tmp_path, conflict):
    changes, state = ChangeManager(tmp_path), TurnState()
    first = tmp_path / "first.py"
    changes.apply(changes.prepare(request_path=first.name, target=first, build_content=lambda _: b"a"))
    path = tmp_path / "main.py"
    path.write_bytes(b"a b")

    def confirm(change):
        if conflict:
            path.write_bytes(b"user edit")
        return conflict

    events = Mock(spec=AgentEvents)
    events.confirm_file_change.side_effect = confirm
    edits = [{"old_string": "a", "new_string": "A"}, {"old_string": "b", "new_string": "B"}]
    call = ToolCall("batch", "multi_edit", json.dumps({"path": path.name, "edits": edits}))
    result = asyncio.run(execute_tool_call(
        call, workspace=tmp_path, events=events, changes=changes, state=state,
    ))
    assert "工具执行失败" in result["content"] and not state.verification.has_changes
    assert path.read_bytes() == (b"user edit" if conflict else b"a b")
    changes.undo()
    assert not first.exists()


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
    monkeypatch.setattr("mini_agent.cli.input.TerminalInput.read_approval", prompt)
    content = "[red]demo[/red]\x1b[2J"
    invoke(tmp_path, display, content=content)
    assert (tmp_path / "main.py").exists() == approved
    if stdin and terminal:
        text = output.getvalue()
        assert text.index(r"+[red]demo[/red]\x1b[2J") < text.index("是否应用")
        assert "\x1b[2J" not in text
    else:
        prompt.assert_not_called()


@pytest.mark.parametrize("answer", ["n", "y"])
def test_nested_preview_and_approval_wait(tmp_path, monkeypatch, answer):
    output = StringIO()
    console = Console(file=output, force_terminal=True, color_system=None, width=240)
    now = [0.0]
    monkeypatch.setattr("mini_agent.cli.display.perf_counter", lambda: now[0])
    # 两次调用计时点相隔 62 秒，其中审批输入占用 60 秒。
    monkeypatch.setattr("mini_agent.agent.tool_executor.perf_counter", iter([0.0, 62.0]).__next__)
    display = TurnDisplay(console, SessionUsage(), verbose=False)
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: True))

    def confirm(self, extra):
        assert not (tmp_path / "src").exists()
        assert "将同时创建以下目录" in output.getvalue()
        assert "+ 'src'" in output.getvalue() and "+ 'src/pkg'" in output.getvalue()
        now[0] += 60
        return answer

    monkeypatch.setattr("mini_agent.cli.input.TerminalInput.read_approval", confirm)
    invoke(tmp_path, display, path="src/pkg/main.py", content="pass")
    assert (tmp_path / "src").exists() == (answer == "y")
    assert display.tools.waiting == 60 and display.tools.execution == 2
    assert display.tools.failed == int(answer == "n")
    assert display.tool_count == 1


def test_file_parent_explained_before_approval(tmp_path):
    (tmp_path / "src").write_bytes(b"user")
    events = Mock(spec=AgentEvents)
    result = invoke(tmp_path, events, path="src/pkg/main.py", content="pass")
    assert "不是目录" in result and str(tmp_path) not in result
    events.confirm_file_change.assert_not_called()
    assert (tmp_path / "src").read_bytes() == b"user"


@pytest.mark.parametrize("path", ["../outside/a.py", ".git/new/a.py", "pkg/.env"])
def test_nested_denial_never_creates_directory(tmp_path, path):
    root = tmp_path / "work"
    root.mkdir()
    assert "禁止" in invoke(root, path=path, content="pass")
    assert not list(root.iterdir()) and not (tmp_path / "outside").exists()
