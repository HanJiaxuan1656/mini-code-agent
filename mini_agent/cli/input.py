"""普通消息保留多行编辑，审批只接收当前提示出现后的独立选择。"""
import os
import sys
from time import monotonic

from prompt_toolkit import PromptSession
from prompt_toolkit.history import DummyHistory, InMemoryHistory
from prompt_toolkit.input import create_input
from prompt_toolkit.input.typeahead import clear_typeahead
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.utils import is_dumb_terminal
from rich.console import Console


def _flush_terminal() -> None:
    """清掉已到达系统终端、尚未被编辑器读取的输入。"""
    fd = sys.stdin.fileno()
    if os.name == "nt":
        import ctypes
        import msvcrt
        from ctypes.wintypes import HANDLE

        handle = HANDLE(msvcrt.get_osfhandle(fd))
        if not ctypes.windll.kernel32.FlushConsoleInputBuffer(handle):
            raise ctypes.WinError()
    else:
        import termios

        try:
            termios.tcflush(fd, termios.TCIFLUSH)
        except termios.error as exc:
            raise OSError("无法隔离终端输入") from exc


class TerminalInput:
    def __init__(self, console: Console):
        self.console = console
        self.history = InMemoryHistory()
        self.literal = False

    def _interactive(self) -> bool:
        return (sys.stdin.isatty() and sys.stdout.isatty()
                and self.console.is_terminal and not is_dumb_terminal())

    def read_message(self) -> str:
        self.literal = False
        if not self._interactive():
            # 管道仍可按行提供普通问题，不能用作审批通道。
            return input("")
        return self._edit_message()

    def _edit_message(self) -> str:
        keys = KeyBindings()
        block = False
        last = float("-inf")
        rapid = 0

        def changed(buffer) -> None:
            nonlocal last, rapid
            now = monotonic()
            rapid = rapid + 1 if now - last < 0.012 else 1
            last = now

        @keys.add(Keys.BracketedPaste)
        def paste(event: KeyPressEvent) -> None:
            nonlocal rapid
            self.literal = True
            event.current_buffer.insert_text(event.data.replace("\r\n", "\n").replace("\r", "\n"))
            rapid = 0

        @keys.add("escape", "enter")
        @keys.add("tab")
        def insert(event: KeyPressEvent) -> None:
            event.current_buffer.insert_text("\t" if event.key_sequence[-1].key == Keys.Tab else "\n")

        @keys.add("enter")
        @keys.add("c-j")
        def enter(event: KeyPressEvent) -> None:
            nonlocal block
            buffer = event.current_buffer
            # 部分终端把粘贴拆成普通按键。队列内还有正文或连续快速输入时保留换行。
            more = any(k.key != Keys.CPRResponse for k in event.app.key_processor.input_queue)
            if block or more or (rapid >= 3 and monotonic() - last < 0.06):
                buffer.insert_text("\n")
            elif not self.literal and buffer.text == "/paste":
                block = self.literal = True
                buffer.reset()
            else:
                buffer.validate_and_handle()

        @keys.add("c-d")
        def submit_block(event: KeyPressEvent) -> None:
            if block:
                event.current_buffer.validate_and_handle()
            elif not event.current_buffer.text:
                event.app.exit(exception=EOFError())
            else:
                event.current_buffer.delete()

        @keys.add("c-c")
        def cancel(event: KeyPressEvent) -> None:
            if event.current_buffer.text or block:
                event.app.exit(result="")
            else:
                event.app.exit(exception=KeyboardInterrupt())

        session = PromptSession(
            message=lambda: "粘贴模式（Ctrl+D 提交）❯ " if block else "❯ ",
            multiline=True, prompt_continuation="  ", key_bindings=keys, history=self.history,
        )
        session.default_buffer.on_text_changed += changed
        try:
            return session.prompt()
        finally:
            clear_typeahead(session.app.input)

    def read_approval(self, extra: str = "") -> str:
        if not self._interactive():
            return ""
        options = {"y", "yes", "n", "no", "", *extra}
        while True:
            try:
                answer = self._choice()
            except (OSError, EOFError):
                self.console.print("  无法安全读取审批，已拒绝。", style="yellow")
                return ""
            if answer is not None and answer.strip().lower() in options:
                return answer.strip().lower()
            self.console.print("  请手动输入上方选项，回车默认拒绝。", style="yellow")

    def _choice(self) -> str | None:
        keys = KeyBindings()
        last = float("-inf")

        @keys.add(Keys.BracketedPaste)
        def reject_paste(event: KeyPressEvent) -> None:
            # 结束本次读取并重新提示，不能沿用粘贴前已输入的选项。
            event.app.exit(result=None)

        @keys.add("enter")
        @keys.add("c-j")
        def confirm(event: KeyPressEvent) -> None:
            text = event.current_buffer.text
            queued = any(k.key != Keys.CPRResponse for k in event.app.key_processor.input_queue)
            if queued or (text and monotonic() - last < 0.02):
                event.app.exit(result=None)
            else:
                event.app.exit(result=text)

        def changed(buffer) -> None:
            nonlocal last
            last = monotonic()

        # 不复用消息编辑器、历史或解析器。审批回调在 Agent 的事件循环中同步执行。
        session = PromptSession(
            "  › ", key_bindings=keys, history=DummyHistory(), input=create_input(),
        )
        session.default_buffer.on_text_changed += changed

        def fresh_input() -> None:
            # 编辑器预读与操作系统排队的数据是两个独立来源。
            clear_typeahead(session.app.input)
            _flush_terminal()

        try:
            return session.prompt(in_thread=True, pre_run=fresh_input)
        finally:
            clear_typeahead(session.app.input)
            session.app.input.close()
