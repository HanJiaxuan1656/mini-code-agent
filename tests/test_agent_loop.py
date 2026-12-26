import asyncio

import pytest

from mini_agent.agent.loop import MaxStepsExceededError, run_agent
from mini_agent.cli.app import run_cli
from mini_agent.llm.exceptions import IncompleteResponseError
from mini_agent.llm.schemas import StreamFinished, TextDelta, ToolCall
from mini_agent.llm.usage import SessionUsage
from mini_agent.tools.definitions import TOOL_DEFINITIONS


READ_NOTE = StreamFinished("tool_calls", tool_calls=(
    ToolCall("call_1", "read_file", '{"path":"note.txt"}'),
))
STOP = StreamFinished("stop")


class ScriptedClient:
    """每次请求依次返回一组预设的流式事件。"""

    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []
        self.usage = SessionUsage()

    async def chat_stream(self, messages, *, tools):
        # 循环会继续追加消息，保存请求当时的列表。
        self.requests.append((messages.copy(), tools))
        for event in next(self.steps):
            yield event


def run_turn(client, workspace, *, max_steps=2):
    messages = [{"role": "user", "content": "读取 note.txt"}]
    asyncio.run(run_agent(
        client, messages, workspace=workspace, max_steps=max_steps,
        on_text=lambda text: None,
        on_step_finished=lambda step, usage: None,
        on_tool=lambda name: None,
    ))
    return messages


def test_last_step_can_answer_with_file_content(tmp_path):
    (tmp_path / "note.txt").write_text("蓝色", encoding="utf-8")
    client = ScriptedClient([READ_NOTE], [TextDelta("蓝"), TextDelta("色"), STOP])
    messages = run_turn(client, tmp_path)

    assert len(client.requests) == 2
    assert client.requests[0] == (messages[:1], TOOL_DEFINITIONS)
    assert client.requests[1] == (messages[:3], TOOL_DEFINITIONS)
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[1]["tool_calls"][0]["id"] == "call_1"
    assert messages[2] == {"role": "tool", "tool_call_id": "call_1", "content": "蓝色"}
    assert messages[3]["content"] == "蓝色"


def test_last_step_stops_before_executing_another_tool(tmp_path, monkeypatch):
    executed = []

    def record_call(call, *, workspace):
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
    user_inputs = iter(["第一轮", "读取 note.txt", "继续", "/exit"])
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
