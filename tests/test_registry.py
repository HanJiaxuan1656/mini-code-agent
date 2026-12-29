import asyncio
from unittest.mock import Mock

import pytest

from mini_agent.agent.events import AgentEvents
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.llm.schemas import ToolCall
from mini_agent.permissions.schemas import Action, PermissionRequest
from mini_agent.tools.base import Tool
from mini_agent.tools.context import ToolContext
from mini_agent.tools.read_file import ReadFileTool
from mini_agent.tools.registry import ToolRegistry


class FileNameTool(Tool):
    """测试使用另一种参数结构的工具能否接收已授权的执行上下文。"""

    tool_name = "file_name"
    description = "返回授权目标的文件名"
    source: str

    def permission_request(self) -> PermissionRequest:
        return PermissionRequest(Action.READ, self.source)

    def execute(self, *, context: ToolContext) -> str:
        target = context.target
        assert target is not None and target.is_absolute()
        assert target == context.workspace / self.source
        return target.name


def test_dispatch_second_tool_from_same_registry(monkeypatch, tmp_path):
    registry = ToolRegistry(ReadFileTool, FileNameTool)
    monkeypatch.setattr("mini_agent.agent.tool_executor.TOOL_REGISTRY", registry)
    functions = {t["function"]["name"]: t["function"] for t in registry.definitions()}
    assert set(functions) == {"read_file", "file_name"}
    assert set(functions["file_name"]["parameters"]["properties"]) == {"source"}

    events = Mock(spec=AgentEvents)
    call = ToolCall("c2", "file_name", '{"source":"docs/说明.md"}')
    message = asyncio.run(execute_tool_call(call, workspace=tmp_path, events=events))
    assert message == {"role": "tool", "tool_call_id": "c2", "content": "说明.md"}
    events.confirm_permission.assert_not_called()
    events.on_tool_started.assert_called_once_with("file_name", "")
    events.on_tool_finished.assert_called_once_with("file_name", None)


def test_duplicate_registration_fails_at_startup():
    with pytest.raises(ValueError, match="工具名称重复"):
        ToolRegistry(ReadFileTool, ReadFileTool)


@pytest.mark.parametrize(("name", "arguments", "reason"), [
    ("unknown", "{}", "未知工具"),
    ("read_file", "{}", "缺少必填参数"),
    ("read_file", '{"path":123}', "必须是字符串"),
    ("read_file", '{"path":""}', "长度不足"),
])
def test_invalid_call_returns_error_before_execution(name, arguments, reason, tmp_path, monkeypatch):
    execute = Mock()
    monkeypatch.setattr(ReadFileTool, "execute", execute)
    events = Mock(spec=AgentEvents)
    call = ToolCall("bad", name, arguments)
    message = asyncio.run(execute_tool_call(call, workspace=tmp_path, events=events))

    execute.assert_not_called()
    events.on_tool_started.assert_not_called()
    events.on_tool_finished.assert_called_once()
    assert message["tool_call_id"] == "bad"
    assert reason in message["content"]
