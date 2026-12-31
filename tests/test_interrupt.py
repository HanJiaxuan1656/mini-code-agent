"""中断后检查下一轮真正发送的历史和临时工作区中的文件。"""
import asyncio
from unittest.mock import Mock

import pytest

from mini_agent.agent.loop import run_agent
from mini_agent.cli.app import run_cli
from mini_agent.cli.display import TurnDisplay
from mini_agent.llm.schemas import StreamFinished, TextDelta, ToolCall
from mini_agent.llm.usage import SessionUsage


WRITE = ToolCall("write", "write_file", '{"path":"main.py","content":"new"}')
TEST = ToolCall("test", "run_tests", "{}")
LATER = ToolCall("later", "write_file", '{"path":"other.py","content":"unexpected"}')


class InterruptClient:
    config = Mock(model="offline")

    def __init__(self, *steps):
        self.usage = SessionUsage()
        self.requests = []
        self.steps = iter(steps)

    async def chat_stream(self, messages, *, tools):
        self.requests.append(messages.copy())
        step = next(self.steps)
        if isinstance(step, tuple):
            yield StreamFinished("tool_calls", tool_calls=step)
        elif step is None:
            yield TextDelta("未完成的流式草稿")
            raise KeyboardInterrupt
        else:
            yield TextDelta(step)
            yield StreamFinished("stop")


def run_session(client, root, monkeypatch, *inputs):
    answers = iter([*inputs, "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    approve = Mock(return_value=True)
    monkeypatch.setattr(TurnDisplay, "confirm_file_change", approve)
    with asyncio.Runner() as runner:
        assert run_cli(runner, client, workspace=root) == 0
    return approve


@pytest.mark.parametrize("written", [True, False])
def test_ctrl_c_during_stream_keeps_only_complete_messages(tmp_path, monkeypatch, written):
    steps = [(WRITE,)] if written else []
    client = InterruptClient("上一轮", *steps, None, "恢复")
    approve = run_session(client, tmp_path, monkeypatch, "你好", "修改文件", "继续")
    interrupted, resumed = client.requests[-2:]
    assert resumed[:-2] == interrupted
    assert resumed[-2]["role"] == "assistant" and "中断" in resumed[-2]["content"]
    assert resumed[-1] == {"role": "user", "content": "继续"}
    assert "未完成的流式草稿" not in repr(resumed)
    assert approve.call_count == int(written)
    if written:
        assert interrupted[-1]["tool_call_id"] == "write"
        assert "已成功创建" in interrupted[-1]["content"]
        assert (tmp_path / "main.py").read_bytes() == b"new"


def test_ctrl_c_mid_batch_keeps_write_and_undo(tmp_path, monkeypatch):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    # 前后两批复用同一 ID，补全时只能检查最后一批。
    read = ToolCall("test", "read_file", '{"path":"main.py"}')
    client = InterruptClient((read,), (WRITE, TEST, LATER), "收到")
    confirm = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(TurnDisplay, "confirm_execution", confirm)
    approve = run_session(client, tmp_path, monkeypatch, "修改并验证", "/undo", "继续")
    assert len(client.requests) == 3
    assert client.requests[-1][0]["role"] == "system"
    batch, write, test, later, notice, undo, user = client.requests[-1][4:]
    assert [c["id"] for c in batch["tool_calls"]] == ["write", "test", "later"]
    assert [m["tool_call_id"] for m in (write, test, later)] == ["write", "test", "later"]
    assert "已成功修改" in write["content"]
    assert "中断" in test["content"] and "无法确认" in test["content"]
    assert "未执行" in later["content"]
    assert "中断" in notice["content"] and "撤销" in undo["content"]
    assert user["content"] == "继续"
    assert path.read_bytes() == b"old" and not (tmp_path / "other.py").exists()
    approve.assert_called_once()
    confirm.assert_called_once()


@pytest.mark.parametrize("during", [True, False])
def test_async_cancel_pairs_results_and_propagates(tmp_path, monkeypatch, during):
    client = InterruptClient((WRITE, TEST, LATER), "不应再次请求")
    messages = [{"role": "user", "content": "检查"}]
    executed = []

    async def execute(call, **kwargs):
        executed.append(call.id)
        if during and call == TEST:
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        if not during and call == WRITE:
            # 同步工具返回时可能已有待处理的取消请求。
            asyncio.current_task().cancel()
        return {"role": "tool", "tool_call_id": call.id, "content": "已完成"}

    monkeypatch.setattr("mini_agent.agent.loop.execute_tool_call", execute)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_agent(client, messages, workspace=tmp_path))
    assert len(client.requests) == 1
    assert executed == (["write", "test"] if during else ["write"])
    assert [m["tool_call_id"] for m in messages[2:]] == ["write", "test", "later"]
    assert messages[2]["content"] == "已完成"
    assert ("无法确认" if during else "未执行") in messages[3]["content"]
    assert "未执行" in messages[4]["content"]
