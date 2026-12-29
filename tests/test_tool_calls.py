import asyncio
import json
from unittest.mock import Mock

import httpx2
import pytest
from openai.types.chat import ChatCompletionMessageFunctionToolCall

from mini_agent.agent.loop import run_agent
from mini_agent.agent.messages import build_assistant_message
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.config.schemas import LLMConfig
from mini_agent.llm.client import LLMClient, check_finish_reason
from mini_agent.llm.exceptions import IncompleteResponseError
from mini_agent.llm.schemas import StreamFinished, ToolCall
from mini_agent.llm.tool_calls import parse_tool_calls
from mini_agent.tools.definitions import TOOL_DEFINITIONS


def offline_client(monkeypatch, respond):
    """保留 SDK 的请求序列化和响应解析，只替换 HTTP 发送。"""
    async def send(self, request, **kwargs):
        response = respond(json.loads(request.content))
        response.request = request
        return response

    monkeypatch.setattr(httpx2.AsyncClient, "send", send)
    config = LLMConfig(model="offline", base_url="https://mock.invalid/v1", max_retries=0)
    return LLMClient(config, api_key="offline")


def test_read_file_round_trip(monkeypatch, tmp_path):
    """两次模拟请求之间，实际读取临时文件并回传匹配的结果。"""
    (tmp_path / "note.md").write_text("第一章", encoding="utf-8")
    user = {"role": "user", "content": "读取 note.md"}
    call = {
        "id": "c1", "type": "function",
        "function": {"name": "read_file", "arguments": '{"path":"note.md"}'},
    }

    def respond(body):
        if len(body["messages"]) == 1:
            assert body["tools"] == TOOL_DEFINITIONS
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
            reason = "tool_calls"
        else:
            assert "tools" not in body
            assert body["messages"] == [
                user,
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": "第一章"},
            ]
            message = {"role": "assistant", "content": "已读"}
            reason = "stop"
        return httpx2.Response(200, json={
            "id": "r", "model": "offline", "created": 1, "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": reason}],
        })

    async def run():
        client = offline_client(monkeypatch, respond)
        try:
            result = await client.chat([user], tools=TOOL_DEFINITIONS)
            tool = await execute_tool_call(result.tool_calls[0], workspace=tmp_path)
            answer = await client.chat([user, build_assistant_message(result), tool])
            assert answer.content == "已读"
            assert answer.tool_calls == ()
        finally:
            await client.close()

    asyncio.run(run())


def tool_stream_response(events):
    """将增量片段编码成 SDK 能直接读取的 SSE 流，最后发送结束标志。"""
    data = ""
    for delta in [*events, {}]:
        choice = {"index": 0, "delta": delta, "finish_reason": None if delta else "tool_calls"}
        data += "data: " + json.dumps({"choices": [choice]}) + "\n\n"
    return httpx2.Response(
        200, headers={"content-type": "text/event-stream"}, content=data + "data: [DONE]\n\n"
    )


def test_stream_keeps_interleaved_arguments_separate(monkeypatch):
    def respond(body):
        assert body["stream"] and body["tools"] == TOOL_DEFINITIONS
        events = []
        # 第二个调用先结束，最终仍应按 index 排序。
        for index, part in [(0, '{"path":"'), (1, '{"path":"'), (1, 'b"}'), (0, 'a"}')]:
            delta = {"index": index, "function": {"arguments": part}}
            if part.startswith("{"):
                delta.update(id=f"c{index}", type="function")
                delta["function"]["name"] = "read_file"
            events.append({"tool_calls": [delta]})
        return tool_stream_response(events)

    async def run():
        client = offline_client(monkeypatch, respond)
        try:
            messages = [{"role": "user", "content": "读取两个文件"}]
            events = [e async for e in client.chat_stream(messages, tools=TOOL_DEFINITIONS)]
            assert events == [StreamFinished("tool_calls", tool_calls=(
                ToolCall("c0", "read_file", '{"path":"a"}'),
                ToolCall("c1", "read_file", '{"path":"b"}'),
            ))]
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize(("second", "reason"), [
    ({"index": 0, "id": "different"}, "冲突的 ID"),
    ({"index": 0, "function": {"name": "other"}}, "冲突的工具名称"),
    ({"index": 1, "id": "c1", "function": {"name": "read_file", "arguments": "{}"}}, "重复"),
])
def test_invalid_stream_stops_before_any_tool_runs(second, reason, monkeypatch, tmp_path):
    # 即使第一个调用已经收齐，也必须等整批通过校验后才能执行。
    first = {
        "index": 0, "id": "c1", "type": "function",
        "function": {"name": "read_file", "arguments": '{"path":"note.txt"}'},
    }
    execute = Mock(side_effect=AssertionError("异常响应不应触发工具执行"))
    monkeypatch.setattr("mini_agent.agent.loop.execute_tool_call", execute)
    messages = [{"role": "user", "content": "读取文件"}]

    def respond(body):
        return tool_stream_response([{"tool_calls": [first]}, {"tool_calls": [second]}])

    async def run():
        client = offline_client(monkeypatch, respond)
        try:
            with pytest.raises(IncompleteResponseError, match=reason):
                await run_agent(client, messages, workspace=tmp_path)
        finally:
            await client.close()

    asyncio.run(run())
    execute.assert_not_called()
    assert len(messages) == 1


@pytest.mark.parametrize(("call_id", "name", "reason"), [
    ("c1", "read_file", "重复"),
    ("  ", "read_file", "缺少有效"),
    ("c2", "  ", "缺少有效"),
])
def test_non_streaming_rejects_ambiguous_calls(call_id, name, reason):
    # 非流式入口直接接收完整的 SDK 对象，也要拒绝重复 ID 和纯空白字段。
    def make_call(identifier, tool_name):
        return ChatCompletionMessageFunctionToolCall.model_validate({
            "id": identifier, "type": "function",
            "function": {"name": tool_name, "arguments": '{"path":"note.txt"}'},
        })

    with pytest.raises(IncompleteResponseError, match=reason):
        parse_tool_calls([make_call("c1", "read_file"), make_call(call_id, name)])


def test_model_cannot_override_workspace(tmp_path):
    call = ToolCall("bad", "read_file", '{"path":"x","workspace":".."}')
    message = asyncio.run(execute_tool_call(call, workspace=tmp_path))
    assert message["tool_call_id"] == "bad"
    assert "未声明的额外参数" in message["content"]
    assert ".." not in message["content"]


def test_missing_calls_cannot_finish_as_tool_calls():
    with pytest.raises(IncompleteResponseError):
        check_finish_reason("tool_calls", ())
