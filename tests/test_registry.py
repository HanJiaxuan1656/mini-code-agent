from pathlib import Path
from unittest.mock import Mock

import pytest

from mini_agent.agent.events import AgentEvents
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.llm.schemas import ToolCall
from mini_agent.tools.base import Tool
from mini_agent.tools.read_file import ReadFileTool
from mini_agent.tools.registry import ToolRegistry


class EchoTool(Tool):
    """仅供测试使用，故意采用与 read_file 不同的参数。"""

    tool_name = "echo"
    description = "返回输入文本"
    text: str

    def execute(self, *, workspace: Path) -> str:
        return self.text


def test_dispatch_second_tool_from_same_registry(monkeypatch, tmp_path):
    registry = ToolRegistry(ReadFileTool, EchoTool)
    monkeypatch.setattr("mini_agent.agent.tool_executor.TOOL_REGISTRY", registry)
    functions = {t["function"]["name"]: t["function"] for t in registry.definitions()}
    assert set(functions) == {"read_file", "echo"}
    assert set(functions["echo"]["parameters"]["properties"]) == {"text"}

    events = Mock(spec=AgentEvents)
    call = ToolCall("c2", "echo", '{"text":"第二个工具"}')
    message = execute_tool_call(call, workspace=tmp_path, events=events)
    assert message == {"role": "tool", "tool_call_id": "c2", "content": "第二个工具"}
    events.on_tool_started.assert_called_once_with("echo", "")
    events.on_tool_finished.assert_called_once_with("echo", None)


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
    message = execute_tool_call(call, workspace=tmp_path, events=events)

    execute.assert_not_called()
    events.on_tool_started.assert_not_called()
    events.on_tool_finished.assert_called_once()
    assert message["tool_call_id"] == "bad"
    assert reason in message["content"]
