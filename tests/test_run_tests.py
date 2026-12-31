"""测试工具的审批、计划一致性与结果回传。"""
import asyncio
import sys
from io import StringIO
from unittest.mock import AsyncMock, Mock

import pytest
from rich.console import Console

from mini_agent.agent.events import AgentEvents
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.cli.display import TurnDisplay
from mini_agent.execution.local import LocalExecutor
from mini_agent.execution.schemas import ExecutionResult, build_test_plan
from mini_agent.llm.schemas import ToolCall
from mini_agent.llm.usage import SessionUsage
from mini_agent.permissions.schemas import ReadScope
from mini_agent.tools.definitions import TOOL_DEFINITIONS
from mini_agent.tools.exceptions import ToolExecutionError


def invoke(root, executor, events=None, arguments="{}"):
    message = asyncio.run(execute_tool_call(
        ToolCall("check", "run_tests", arguments),
        workspace=root, events=events, executor=executor,
    ))
    assert message["role"] == "tool" and message["tool_call_id"] == "check"
    return message["content"]


@pytest.mark.parametrize("arguments", [
    '{"command":"echo"}', '{"cwd":".."}', '{"env":{}}', '{"timeout":0}', '{"argv":[]}',
])
def test_model_cannot_override_plan(tmp_path, arguments):
    schema, = [
        t["function"]["parameters"] for t in TOOL_DEFINITIONS
        if t["function"]["name"] == "run_tests"
    ]
    assert schema["properties"] == {} and schema["additionalProperties"] is False
    events, executor = Mock(spec=AgentEvents), AsyncMock()
    assert "参数错误" in invoke(tmp_path, executor, events, arguments)
    events.confirm_execution.assert_not_called()
    executor.run.assert_not_called()


def test_default_and_read_scope_cannot_authorize_execution(tmp_path):
    executor = AsyncMock()
    assert "未运行测试" in invoke(tmp_path, executor)
    events = Mock(spec=AgentEvents)
    events.confirm_execution.return_value = ReadScope.SESSION
    assert "未运行测试" in invoke(tmp_path, executor, events)
    executor.run.assert_not_called()


def test_reapproval_and_same_plan_after_workspace_check(tmp_path):
    executor = AsyncMock()
    executor.run.return_value = ExecutionResult(None, "局部输出", "", True, 30, True)
    events = Mock(spec=AgentEvents)
    events.confirm_execution.side_effect = [True, False]
    output = invoke(tmp_path, executor, events)
    assert "测试超时" in output and "已截断" in output and "局部输出" in output
    plan = events.confirm_execution.call_args.args[0]
    assert plan == build_test_plan(tmp_path.resolve())
    assert plan.argv == (sys.executable, "-m", "pytest", "--verbosity=-1", "--tb=short", ".")
    assert executor.run.await_args.args[0] is plan
    assert "未运行测试" in invoke(tmp_path, executor, events)
    assert events.confirm_execution.call_count == 2
    executor.run.assert_awaited_once()
    events.confirm_permission.assert_not_called()


def test_same_path_replaced_during_approval(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    events, executor = Mock(spec=AgentEvents), AsyncMock()

    def replace_workspace(plan):
        root.rename(tmp_path / "original")
        root.mkdir()
        return True

    events.confirm_execution.side_effect = replace_workspace
    assert "发生变化" in invoke(root, executor, events)
    executor.run.assert_not_called()


@pytest.mark.parametrize("quiet,expected,counts", [
    ("-q", 2, "2 passed"), ("-qq", 3, "1 failed, 1 passed"),
])
def test_project_quiet_options_do_not_hide_counts(tmp_path, quiet, expected, counts):
    (tmp_path / "pyproject.toml").write_text(
        f'[tool.pytest.ini_options]\naddopts = "{quiet}"\n', encoding="utf-8",
    )
    (tmp_path / "test_math.py").write_text(
        f"def test_one(): assert True\ndef test_two(): assert 1 + 1 == {expected}\n",
        encoding="utf-8",
    )
    events = Mock(spec=AgentEvents)
    events.confirm_execution.return_value = True
    result = invoke(tmp_path, LocalExecutor(), events)
    assert f"pytest 报告 {counts}" in result.splitlines()[0]
    assert events.on_execution_finished.call_args.args[0].succeeded == (expected == 2)


def test_launch_error_returns_tool_message(tmp_path):
    events, executor = Mock(spec=AgentEvents), AsyncMock()
    events.confirm_execution.return_value = True
    executor.run.side_effect = ToolExecutionError("无法启动测试进程")
    assert "工具执行失败：无法启动测试进程" in invoke(tmp_path, executor, events)
    events.on_execution_finished.assert_not_called()


@pytest.mark.parametrize("stdin,terminal,answer,approved", [
    (False, True, "y", False), (True, False, "y", False),
    (True, True, "s", False), (True, True, "", False), (True, True, EOFError(), False),
    (True, True, " YES ", True),
])
def test_execution_prompt_and_failure_summary(tmp_path, monkeypatch, stdin, terminal, answer, approved):
    output = StringIO()
    console = Console(file=output, force_terminal=terminal, color_system=None, width=220)
    events = TurnDisplay(console, SessionUsage(), verbose=False)
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: stdin))
    prompt = Mock(side_effect=[answer])
    monkeypatch.setattr("mini_agent.cli.input.TerminalInput.read_approval", prompt)
    executor = AsyncMock()
    executor.run.return_value = ExecutionResult(1, "failed", "error", False, 0.1)
    content = invoke(tmp_path, executor, events)
    text = output.getvalue()
    if stdin and terminal:
        assert "-m pytest --verbosity=-1 --tb=short ." in text and "30 秒" in text
        assert "没有沙箱" in text and "发送给模型" in text
        assert repr(str(tmp_path.resolve())) in text
    else:
        prompt.assert_not_called()
    assert "执行成功" not in text and events.tool_count == 1
    if approved:
        assert "测试失败" in text and "退出码 1" in text
        assert "failed" in content and "error" in content
    else:
        executor.run.assert_not_called()
