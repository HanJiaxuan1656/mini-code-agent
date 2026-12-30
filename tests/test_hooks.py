"""工具调用的检查时机、结束通知与异常处理。"""
import asyncio
from unittest.mock import Mock

import pytest

from mini_agent.agent.events import AgentEvents
from mini_agent.agent.hooks import ToolHooks, ToolOutcome, read_only
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.changes.manager import ChangeManager
from mini_agent.llm.schemas import ToolCall
from mini_agent.permissions.schemas import Action


@pytest.mark.parametrize("arguments,reason,error_type,valid", [
    ("{}", "缺少必填参数", "ToolInputError", False),
    ('{"path":".env"}', "禁止访问敏感文件", "ToolPermissionError", True),
])
def test_validation_before_hook_and_policy_after_it(tmp_path, arguments, reason, error_type, valid):
    (tmp_path / ".env").write_bytes(b"PRIVATE_MARKER")
    events = Mock(spec=AgentEvents)
    before, after = Mock(side_effect=read_only), Mock()
    result = asyncio.run(execute_tool_call(
        ToolCall("read", "read_file", arguments), workspace=tmp_path, events=events,
        hooks=ToolHooks(before=before, after=after),
    ))
    if valid:
        before.assert_called_once_with(Action.READ)
    else:
        before.assert_not_called()
    assert reason in result["content"] and "PRIVATE_MARKER" not in result["content"]
    events.on_tool_started.assert_not_called()
    events.on_tool_finished.assert_called_once()
    after.assert_called_once_with(ToolOutcome("read", "read_file", False, error_type))


def test_broken_check_prevents_write_before_any_approval(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_bytes(b"old")
    events, after = Mock(spec=AgentEvents), Mock()
    before = Mock(side_effect=RuntimeError("PRIVATE_MARKER"))
    result = asyncio.run(execute_tool_call(
        ToolCall("w", "write_file", '{"path":"config.yaml","content":"new"}'),
        workspace=tmp_path, changes=ChangeManager(tmp_path), events=events,
        hooks=ToolHooks(before=before, after=after),
    ))
    assert "前置检查异常" in result["content"] and "PRIVATE_MARKER" not in result["content"]
    before.assert_called_once_with(Action.WRITE)
    events.confirm_permission.assert_not_called()
    events.confirm_file_change.assert_not_called()
    events.on_tool_started.assert_not_called()
    after.assert_called_once_with(ToolOutcome("w", "write_file", False, "ToolPermissionError"))
    assert path.read_bytes() == b"old"


@pytest.mark.parametrize("approve", [True, False])
def test_broken_observer_preserves_write_or_denial(tmp_path, caplog, approve):
    events = Mock(spec=AgentEvents)
    events.confirm_file_change.return_value = approve
    after = Mock(side_effect=RuntimeError("PRIVATE_MARKER"))
    changes = ChangeManager(tmp_path)
    result = asyncio.run(execute_tool_call(
        ToolCall("w", "write_file", '{"path":"note.html","content":"new"}'),
        workspace=tmp_path, changes=changes, events=events, hooks=ToolHooks(after=after),
    ))
    events.confirm_permission.assert_not_called()
    events.confirm_file_change.assert_called_once()
    events.on_tool_started.assert_called_once()
    events.on_tool_finished.assert_called_once()
    error_type = None if approve else "ToolPermissionError"
    after.assert_called_once_with(ToolOutcome("w", "write_file", True, error_type))
    assert "后置 Hook 执行失败" in caplog.text
    assert "PRIVATE_MARKER" not in caplog.text + result["content"]
    path = tmp_path / "note.html"
    if approve:
        assert "已成功创建" in result["content"] and path.read_bytes() == b"new"
        changes.undo()
    else:
        assert "未授权" in result["content"]
    assert not path.exists()
