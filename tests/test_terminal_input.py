"""使用真实的 prompt_toolkit 输入解析和按键分发，不访问模型或剪贴板。"""
import asyncio
import runpy
import sys
from pathlib import Path
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.input.typeahead import store_typeahead
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from mini_agent.cli import input as terminal_input
from mini_agent.cli.app import run_cli
from mini_agent.cli.input import TerminalInput
from mini_agent.llm.schemas import StreamFinished, TextDelta, ToolCall
from mini_agent.llm.usage import SessionUsage


def paste(text):
    return f"\x1b[200~{text}\x1b[201~"


@pytest.fixture
def terminal(monkeypatch):
    # 每组对应一次 prompt。用事件循环依次投递按键，模拟真实的分批到达。
    monkeypatch.setenv("TERM", "xterm-256color")
    batches = []
    now = [0.0]
    monkeypatch.setattr(terminal_input, "monotonic", lambda: now[0])
    original = PromptSession.prompt
    output = StringIO()
    console = Console(file=output, force_terminal=True, color_system=None)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        def prompt(session, **kwargs):
            prepare = kwargs.pop("pre_run", None)
            inputs = batches.pop(0)

            def send():
                if prepare:
                    prepare()
                loop = asyncio.get_running_loop()
                loop.call_later(2, session.app.exit, None, TimeoutError())

                def deliver():
                    now[0] += 1
                    pipe.send_text(inputs.pop(0))

                def next_batch(processor):
                    if inputs and not processor.input_queue:
                        loop.call_soon(deliver)

                session.app.key_processor.after_key_press += next_batch
                loop.call_soon(deliver)
            return original(session, pre_run=send, **kwargs)

        monkeypatch.setattr(TerminalInput, "_interactive", lambda self: True)
        monkeypatch.setattr(terminal_input, "create_input", lambda: pipe)
        monkeypatch.setattr(pipe, "close", lambda: None)
        monkeypatch.setattr(PromptSession, "prompt", prompt)
        monkeypatch.setattr(terminal_input, "_flush_terminal", lambda: None)
        yield TerminalInput(console), batches, pipe, output


def test_literal_multiline_preserves_whitespace_and_history(terminal):
    reader, batches, _, _ = terminal
    text = "记账项目\n\n功能要求：\n  1. SQLite\n\ty\nyes\n/undo\n/exit\n"
    batches.append([paste(text.replace("\n", "\r\n")) + "\r"])
    assert reader.read_message() == text
    assert reader.literal and reader.history.get_strings() == [text]


def test_unmarked_rapid_input_stays_in_editor(terminal):
    reader, batches, _, _ = terminal
    batches.append(["项目要求\r\r  保存\ty\r/undo\r", "\r"])
    assert reader.read_message() == "项目要求\n\n  保存\ty\n/undo\n"


def test_manual_block_and_alt_enter(terminal):
    reader, batches, _, _ = terminal
    batches.extend([["/paste", "\r", "  第一行\r\r第二行\x04"], ["x\x1b\ry", "\r"]])
    assert reader.read_message() == "  第一行\n\n第二行"
    assert reader.literal
    assert reader.read_message() == "x\ny"


def test_ctrl_c_clears_draft_then_exits_when_idle(terminal):
    reader, batches, _, _ = terminal
    batches.extend([["草稿\x03"], ["\x03"]])
    assert reader.read_message() == ""
    assert reader.history.get_strings() == []
    with pytest.raises(KeyboardInterrupt):
        reader.read_message()


@pytest.mark.parametrize("extra,choice", [("", "y"), ("", "yes"), ("ts", "s"), ("ts", "t"), ("v", "v")])
def test_approval_paste_and_typeahead_cannot_authorize(terminal, extra, choice):
    reader, batches, pipe, output = terminal
    store_typeahead(pipe, [KeyPress(choice[0]), KeyPress(Keys.ControlM)])
    batches.extend([[paste(choice + "\nyes\n") + "\r"], ["\r"], [choice, "\r"]])
    assert reader.read_approval(extra) == ""
    assert "请手动输入" in output.getvalue()
    assert reader.read_approval(extra) == choice
    assert not batches and reader.history.get_strings() == []


def test_invalid_options_and_fast_unmarked_approval_retry(terminal):
    reader, batches, _, output = terminal
    batches.extend([["s", "\r"], ["y\ryes\r"], ["y\r"], ["n", "\r"]])
    assert reader.read_approval() == "n"
    assert output.getvalue().count("请手动输入") == 3


def test_failed_input_boundary_denies(terminal, monkeypatch):
    reader, batches, _, _ = terminal
    monkeypatch.setattr(terminal_input, "_flush_terminal", Mock(side_effect=OSError))
    batches.append(["y", "\r"])
    assert reader.read_approval() == ""


def test_approval_interrupted(terminal):
    reader, batches, _, _ = terminal
    batches.append(["\x03"])
    with pytest.raises(KeyboardInterrupt):
        reader.read_approval()


def test_pasted_task_is_one_request_and_cannot_answer_writes(terminal, tmp_path, monkeypatch):
    _, batches, _, _ = terminal
    text = "实现记账项目\n\n功能要求：\n1. 记录\n2. 查询\ny\n/undo\n/exit"
    batches.extend([[paste(text) + "\r"], [paste("y\ny\n")], ["n", "\r"], ["y", "\r"],
                    [paste("/undo") + "\r"], ["/exit", "\r"]])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("mini_agent.cli.app.Console", lambda **kw: Console(
        file=StringIO(), force_terminal=True, color_system=None, width=160,
    ))
    requests = []

    async def stream(messages, *, tools):
        requests.append(messages.copy())
        if len(requests) == 1:
            yield StreamFinished("tool_calls", tool_calls=(
                ToolCall("one", "write_file", '{"path":"a.py","content":"a"}'),
                ToolCall("two", "write_file", '{"path":"b.py","content":"b"}'),
            ))
        else:
            yield TextDelta("收到")
            yield StreamFinished("stop")

    client = SimpleNamespace(usage=SessionUsage(), config=SimpleNamespace(model="offline"), chat_stream=stream)
    with asyncio.Runner() as runner:
        assert run_cli(runner, client, workspace=tmp_path) == 0
    assert len(requests) == 3 and requests[0][-1] == {"role": "user", "content": text}
    assert "未授权" in requests[1][-2]["content"] and "成功" in requests[1][-1]["content"]
    assert requests[2][-1] == {"role": "user", "content": "/undo"}
    assert not (tmp_path / "a.py").exists() and (tmp_path / "b.py").read_text() == "b"
    assert not batches


def test_previous_message_can_be_recalled(terminal):
    reader, batches, _, _ = terminal
    batches.extend([["之前的任务", "\r"], ["\x1b[A", "\r"]])
    assert reader.read_message() == "之前的任务"
    assert reader.read_message() == "之前的任务"


def test_noninteractive_never_reads_approval(monkeypatch):
    reader = TerminalInput(Console(file=StringIO()))
    monkeypatch.setattr(reader, "_choice", Mock(side_effect=AssertionError))
    assert reader.read_approval("ts") == ""


def test_second_interrupt_during_exit_has_no_traceback(monkeypatch):
    # 模拟读入 EOF 后，在打印退出提示的瞬间用户又按了一次 Ctrl+C。
    entry = Path(__file__).resolve().parents[1] / "main.py"
    monkeypatch.setattr(sys, "argv", [str(entry)])
    monkeypatch.setattr("mini_agent.config.loader.load_settings", Mock(return_value=Mock()))
    client = Mock(close=AsyncMock(), usage=SessionUsage())
    client.config.model = "offline"
    monkeypatch.setattr("mini_agent.llm.client.LLMClient", Mock(return_value=client))
    monkeypatch.setattr(TerminalInput, "read_message", Mock(side_effect=EOFError))
    original = Console.print

    def interrupt(self, *args, **kwargs):
        if args and args[0] == "已退出 Mini Coding Agent。":
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Console, "print", interrupt)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(entry), run_name="__main__")
    assert exc.value.code == 130
    client.close.assert_awaited_once()
