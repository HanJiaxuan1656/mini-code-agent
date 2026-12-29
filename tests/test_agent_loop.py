import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from mini_agent.agent.events import AgentEvents
from mini_agent.permissions.schemas import ReadScope
from mini_agent.agent.loop import MaxStepsExceededError, run_agent
from mini_agent.cli.app import run_cli
from mini_agent.cli.display import TurnDisplay
from mini_agent.llm.exceptions import IncompleteResponseError
from mini_agent.llm.schemas import StreamFinished, TextDelta, TokenUsage, ToolCall
from mini_agent.llm.usage import SessionUsage
from mini_agent.tools.definitions import TOOL_DEFINITIONS


READ_NOTE = StreamFinished("tool_calls", tool_calls=(
    ToolCall("call_1", "read_file", '{"path":"note.md"}'),
))
STOP = StreamFinished("stop")


class ScriptedClient:
    """每次请求依次返回一组预设的流式事件。"""

    def __init__(self, *steps):
        self.config = SimpleNamespace(model="offline-model")
        self.steps = iter(steps)
        self.requests = []
        self.usage = SessionUsage()

    async def chat_stream(self, messages, *, tools):
        # 循环会继续追加消息，保存请求当时的列表。
        self.requests.append((messages.copy(), tools))
        # 和真实客户端一样，在流结束时更新会话累计值。
        with self.usage.track_attempt(is_retry=False) as attempt:
            for event in next(self.steps):
                if isinstance(event, StreamFinished):
                    attempt.usage = event.usage
                yield event


def run_turn(client, workspace, *, max_steps=2):
    messages = [{"role": "user", "content": "读取 note.md"}]
    asyncio.run(
        run_agent(client, messages, workspace=workspace, max_steps=max_steps)
    )
    return messages


@pytest.mark.parametrize("expected,code", [(3, 0), (4, 1)])
def test_real_pytest_result_reaches_next_request(tmp_path, expected, code):
    """模型调用和审批是预设的，pytest 在临时工作区实际执行。"""
    (tmp_path / "test_math.py").write_text(
        f"def test_add():\n    assert 1 + 2 == {expected}\n", encoding="utf-8",
    )
    batch = StreamFinished("tool_calls", tool_calls=(
        ToolCall("test", "run_tests", "{}"),
        ToolCall("read", "read_file", '{"path":"test_math.py"}'),
    ))
    client = ScriptedClient([batch], [TextDelta("已收到"), STOP])
    events = Mock(spec=AgentEvents)
    events.confirm_execution.return_value = True
    messages = [{"role": "user", "content": "跑测试"}]
    asyncio.run(run_agent(client, messages, workspace=tmp_path, events=events))
    test, read = client.requests[1][0][-2:]
    assert test["tool_call_id"] == "test" and read["tool_call_id"] == "read"
    assert f"退出码 {code}" in test["content"] and "工具执行失败" not in test["content"]
    assert ("1 passed" if code == 0 else "FAILED test_math.py::test_add") in test["content"]
    events.confirm_execution.assert_called_once()


def test_last_step_can_answer_with_file_content(tmp_path):
    (tmp_path / "note.md").write_text("蓝色", encoding="utf-8")
    client = ScriptedClient([READ_NOTE], [TextDelta("蓝"), TextDelta("色"), STOP])
    messages = run_turn(client, tmp_path)

    assert len(client.requests) == 2
    assert client.requests[0] == (messages[:1], TOOL_DEFINITIONS)
    assert client.requests[1] == (messages[:3], TOOL_DEFINITIONS)
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[1]["tool_calls"][0]["id"] == "call_1"
    assert messages[2] == {"role": "tool", "tool_call_id": "call_1", "content": "蓝色"}
    assert messages[3]["content"] == "蓝色"


@pytest.mark.parametrize("scope, expected_prompts", [
    (ReadScope.ONCE, 3), (ReadScope.TASK, 2), (ReadScope.SESSION, 1),
])
def test_read_scope_across_steps_and_turns(tmp_path, monkeypatch, scope, expected_prompts):
    """第一轮连续两步读取，第二轮再读同一文件。"""
    (tmp_path / "demo.html").write_bytes(b"abc")
    read = StreamFinished("tool_calls", tool_calls=(
        ToolCall("read", "read_file", '{"path":"demo.html"}'),
    ))
    client = ScriptedClient(
        [read], [read], [TextDelta("完成"), STOP],
        [read], [TextDelta("完成"), STOP],
    )
    inputs = iter(["第一轮", "第二轮", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    confirm = Mock(return_value=scope)
    monkeypatch.setattr(TurnDisplay, "confirm_permission", confirm)
    with asyncio.Runner() as runner:
        run_cli(runner, client, workspace=tmp_path)
    assert confirm.call_count == expected_prompts
    for index in (1, 2, 4):
        assert client.requests[index][0][-1]["content"] == "abc"


def test_multiple_tool_calls_and_error_recovery(tmp_path):
    """首个文件名写错，同批调用继续执行，下一步用新 ID 修正文件名。"""
    (tmp_path / "README.md").write_text("Python 项目", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("fastapi", encoding="utf-8")

    # 第一次决策同时发起两次读取。故意把失败的调用放在前面，
    # 以便发现执行器遇到错误后提前退出、遗漏第二个结果的问题。
    first = StreamFinished("tool_calls", tool_calls=(
        ToolCall("c1", "read_file", '{"path":"requirement.txt"}'),
        ToolCall("c2", "read_file", '{"path":"README.md"}'),
    ))
    # 修正路径是预设的模型行为。文件读取、错误转换、消息组装由真实代码完成。
    correction = StreamFinished("tool_calls", tool_calls=(
        ToolCall("c3", "read_file", '{"path":"requirements.txt"}'),
    ))
    client = ScriptedClient([first], [correction], [TextDelta("使用 FastAPI。"), STOP])
    messages = [{"role": "user", "content": "读取 README.md 和 requirements.txt。"}]
    # 拼错的 requirement.txt 需要授权。模拟同意后才会真正检查文件是否存在，
    # 以免把“未授权”当成 S12 要验证的“文件不存在”。
    events = Mock(spec=AgentEvents)
    events.confirm_permission.return_value = ReadScope.ONCE
    asyncio.run(run_agent(client, messages, workspace=tmp_path, max_steps=3, events=events))
    events.confirm_permission.assert_called_once()
    assert events.confirm_permission.call_args.args[0].path == "requirement.txt"

    # 对比每次请求的快照，确认同批的两个结果都在第二次请求之前写入。
    assert len(client.requests) == 3
    second_request, _ = client.requests[1]
    assert [m["role"] for m in second_request] == ["user", "assistant", "tool", "tool"]
    assert [c["id"] for c in second_request[1]["tool_calls"]] == ["c1", "c2"]
    assert second_request[2]["tool_call_id"] == "c1"
    assert "不存在" in second_request[2]["content"]
    assert second_request[3] == {
        "role": "tool", "tool_call_id": "c2", "content": "Python 项目",
    }

    # 已有的失败记录仍然保留，修正后的调用和结果追加在后面。
    third_request, _ = client.requests[2]
    assert third_request[:4] == second_request
    assert third_request[4]["role"] == "assistant"
    assert [c["id"] for c in third_request[4]["tool_calls"]] == ["c3"]
    assert third_request[5] == {"role": "tool", "tool_call_id": "c3", "content": "fastapi"}
    assert len(third_request) == 6
    assert messages == [*third_request, {"role": "assistant", "content": "使用 FastAPI。"}]
    assert client.usage.retry_count == 0


def test_denied_read_does_not_interrupt_batch(tmp_path):
    """同批拒绝和成功都要按原 ID 进入下一次模型请求，敏感内容不能进入历史。"""
    (tmp_path / ".env").write_text("PRIVATE_MARKER", encoding="utf-8")
    (tmp_path / "README.md").write_text("公开说明", encoding="utf-8")
    batch = StreamFinished("tool_calls", tool_calls=(
        ToolCall("private", "read_file", '{"path":".env"}'),
        ToolCall("public", "read_file", '{"path":"README.md"}'),
    ))
    client = ScriptedClient([batch], [TextDelta("结束"), STOP])
    messages = [{"role": "user", "content": "读取两个文件"}]
    events = Mock(spec=AgentEvents)
    asyncio.run(run_agent(client, messages, workspace=tmp_path, events=events))

    denied, allowed = client.requests[1][0][2:]
    assert denied["role"] == "tool" and denied["tool_call_id"] == "private"
    assert "禁止访问敏感文件" in denied["content"]
    assert allowed == {"role": "tool", "tool_call_id": "public", "content": "公开说明"}
    assert "PRIVATE_MARKER" not in repr(messages)
    events.confirm_permission.assert_not_called()
    events.on_tool_started.assert_called_once_with("read_file", "README.md")


def test_last_step_stops_before_executing_another_tool(tmp_path, monkeypatch):
    executed = []

    async def record_call(call, *, workspace, events=None, changes=None, permissions=None, executor=None):
        executed.append(call.id)
        return {"role": "tool", "tool_call_id": call.id, "content": "已读"}

    monkeypatch.setattr("mini_agent.agent.loop.execute_tool_call", record_call)
    client = ScriptedClient([READ_NOTE], [READ_NOTE])
    with pytest.raises(MaxStepsExceededError):
        run_turn(client, tmp_path)
    assert len(client.requests) == 2
    assert executed == ["call_1"]


def test_without_workspace_rejects_unexpected_tool_call():
    client = ScriptedClient([READ_NOTE])
    with pytest.raises(IncompleteResponseError, match="工作区"):
        run_turn(client, None)
    assert client.requests[0][1] is None


def test_cli_discards_incomplete_turn_and_keeps_previous_history(tmp_path, monkeypatch):
    user_inputs = iter(["第一轮", "读取 note.md", "继续", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(user_inputs))
    client = ScriptedClient(
        [TextDelta("你好"), STOP],
        [READ_NOTE],
        [TextDelta("半截")],  # 工具返回后响应中断，缺少结束事件。
        [TextDelta("收到"), STOP],
    )
    with asyncio.Runner() as runner:
        assert run_cli(runner, client, workspace=tmp_path) == 0

    assert client.requests[2][0][-1]["role"] == "tool"
    assert client.requests[3][0] == [
        {"role": "user", "content": "第一轮"},
        {"role": "assistant", "content": "你好"},
        {"role": "user", "content": "继续"},
    ]


def test_cli_summarizes_each_turn_and_handles_usage_locally(tmp_path, monkeypatch, capsys):
    (tmp_path / "note.md").write_text("工具执行失败：这行只是文件内容", encoding="utf-8")
    inputs = iter(["读文件", "/usage", "继续", "/usage", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    client = ScriptedClient(
        [replace(READ_NOTE, usage=TokenUsage(10, 2, 12))],
        [TextDelta("已读"), replace(STOP, usage=TokenUsage(20, 3, 23))],
        [TextDelta("好"), replace(STOP, usage=TokenUsage(4, 1, 5))],
    )
    with asyncio.Runner() as runner:
        run_cli(runner, client, workspace=tmp_path)

    out = capsys.readouterr().out
    assert "offline-model" in out and "Agent · 写入需确认" in out
    assert out.index("Read(note.md)") < out.index("执行成功") < out.index("● 已读")
    assert "read_file 失败" not in out and "[步骤 " not in out
    assert out.count(" 步 · ") == 2
    assert "2 步 · 1 次工具调用 · 35 Tokens" in out
    assert "1 步 · 5 Tokens" in out
    # 表格的列宽取决于终端，只检查内容与累计值。
    totals = [line.split()[-1] for line in out.splitlines() if "已知总 Token" in line]
    assert totals == ["35", "40"]
    assert len(client.requests) == 3
    assert all(m.get("content") != "/usage" for m in client.requests[-1][0])


def test_verbose_shows_steps_tool_failure_and_missing_usage(tmp_path, monkeypatch, capsys):
    inputs = iter(["读文件", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    client = ScriptedClient(
        [READ_NOTE],
        [TextDelta("未找到"), replace(STOP, usage=TokenUsage(5, 2, 7))],
    )
    with asyncio.Runner() as runner:
        run_cli(runner, client, workspace=tmp_path, verbose=True)

    out = capsys.readouterr().out
    assert "[步骤 1] finish_reason=tool_calls" in out
    assert "read_file 失败" in out and "执行成功" not in out
    assert "[步骤 2] finish_reason=stop" in out
    assert out.count(" 步 · ") == 1
    assert "1 次工具调用 · 已知 7 Tokens（1 次请求用量未知）" in out


def test_spinner_stops_on_tool_step_first_text_and_cleanup(capsys):
    console = Mock(is_terminal=True, is_dumb_terminal=False)
    spinner = console.status.return_value
    display = TurnDisplay(console, SessionUsage(), verbose=False)

    display.on_step_started(1)
    display.on_step_finished("tool_calls")
    display.on_step_started(2)
    display.on_text("你")
    assert spinner.method_calls == [call.start(), call.stop()] * 2
    display.on_text("好\n第二行")
    display.on_step_finished("stop")
    display.on_step_started(3)
    display.close_step()  # 等待时中断，走 finally 清理。
    assert spinner.method_calls == [call.start(), call.stop()] * 3
    # 前缀由 Rich 输出，正文由内置 print 流式输出。
    assert sum(c.args == ("● ",) for c in console.print.call_args_list) == 1
    assert capsys.readouterr().out == "你好\n  第二行\n"


def test_cli_write_then_undo_across_turns(tmp_path, monkeypatch):
    """预设模型决策和用户授权，验证真实写入、消息回传与跨轮撤销。"""
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    write = ToolCall("w", "write_file", '{"path":"main.py","content":"new"}')
    client = ScriptedClient(
        [StreamFinished("tool_calls", tool_calls=(write,))],
        [TextDelta("完成"), STOP],
        [TextDelta("下一轮"), STOP],
        [TextDelta("收到"), STOP],
    )
    inputs = iter(["修改", "继续", "/undo", "查看", "/exit"])

    def read_input(prompt):
        value = next(inputs)
        if value == "/undo":
            assert path.read_bytes() == b"new"
        return value

    monkeypatch.setattr("builtins.input", read_input)
    monkeypatch.setattr(TurnDisplay, "confirm_file_change", lambda self, change: True)
    with asyncio.Runner() as runner:
        run_cli(runner, client, workspace=tmp_path)
    assert path.read_bytes() == b"old"
    assert len(client.requests) == 4
    result = client.requests[1][0][-1]
    assert result["role"] == "tool" and result["tool_call_id"] == "w"
    assert "已成功修改" in result["content"]
    assert "/undo" in client.requests[-1][0][-2]["content"]
