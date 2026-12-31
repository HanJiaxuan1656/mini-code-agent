"""S16.5 使用临时文件和模拟终端，验证读取授权复用与折叠预览。"""
import asyncio
import json
import sys
from io import StringIO
from unittest.mock import Mock

import pytest
from rich.console import Console

from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.changes.manager import ChangeManager
from mini_agent.cli.display import TurnDisplay
from mini_agent.llm.schemas import ToolCall
from mini_agent.llm.usage import SessionUsage
from mini_agent.permissions import policy
from mini_agent.permissions.manager import PermissionManager


@pytest.fixture
def terminal(tmp_path, monkeypatch):
    output = StringIO()
    console = Console(file=output, force_terminal=True, color_system=None, width=180)
    display = TurnDisplay(console, SessionUsage(), verbose=False)
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: True))
    prompt = Mock()
    monkeypatch.setattr("mini_agent.cli.input.TerminalInput.read_approval", prompt)
    permissions = PermissionManager()
    changes = ChangeManager(tmp_path)

    def invoke(tool, **args):
        call = ToolCall("op", tool, json.dumps(args))
        return asyncio.run(execute_tool_call(
            call, workspace=tmp_path, events=display, permissions=permissions, changes=changes,
        ))["content"]

    return invoke, prompt, output, changes


def test_task_read_across_tools_still_prompts_for_each_write(tmp_path, terminal):
    invoke, prompt, _, _ = terminal
    path = tmp_path / "demo.html"
    path.write_text("line\n" * 500, encoding="utf-8")
    prompt.side_effect = [" T ", "y", "n"]
    for offset in range(1, 501, 100):
        result = invoke("read_file", path=path.name, offset=offset, limit=100)
        assert result.count("line") == 100
    assert "demo.html:1:" in invoke("grep", pattern="line")
    assert prompt.call_count == 1
    assert "已成功修改" in invoke("write_file", path=path.name, content="new")
    assert "未授权" in invoke("edit_file", path=path.name, old_string="new", new_string="other")
    assert invoke("read_file", path=path.name) == "new"
    assert prompt.call_count == 3


def test_batch_session_only_covers_listed_files(tmp_path, terminal, monkeypatch):
    invoke, prompt, _, _ = terminal
    prompt.side_effect = ["s", "n"]
    for name in ("a.yaml", "b.txt"):
        (tmp_path / name).write_bytes(b"needle")
    assert "needle" in invoke("grep", pattern="needle")
    for name in ("a.yaml", "b.txt"):
        assert invoke("read_file", path=name) == "needle"
    (tmp_path / "other.txt").write_bytes(b"new")
    assert "未授权" in invoke("read_file", path="other.txt")
    monkeypatch.setattr(policy, "DENY_PATTERNS", (*policy.DENY_PATTERNS, "a.yaml"))
    assert "禁止" in invoke("read_file", path="a.yaml")
    assert prompt.call_count == 2


@pytest.mark.parametrize("answers,created", [
    (["y"], True), ([""], False), (["v", "n"], False), (["v", "y"], True),
])
def test_folded_preview_and_undo(tmp_path, terminal, answers, created):
    invoke, prompt, output, changes = terminal
    prompt.side_effect = answers
    path = tmp_path / "demo.py"
    content = "".join(f"line_{n:03}\n" for n in range(500))
    invoke("write_file", path=path.name, content=content)
    shown = output.getvalue()
    assert "已折叠 490 行" in shown
    assert "line_000" in shown and "line_499" in shown
    assert ("line_250" in shown) == ("v" in answers)
    assert prompt.call_count == len(answers)
    if created:
        assert path.read_bytes() == content.encode()
        changes.undo()
    assert not path.exists()


def test_fold_long_line_for_creation_and_replacement(tmp_path, terminal):
    invoke, prompt, output, _ = terminal
    prompt.side_effect = ["y", "v", "n"]
    content = "x" * 4097 + "END"
    invoke("write_file", path="demo.py", content=content)
    assert "已折叠" in output.getvalue() and "END" not in output.getvalue()
    invoke("write_file", path="demo.py", content="new")
    preview, full = output.getvalue().split("修改预览\n")
    assert "+1 行" in preview and "-1 行" in preview
    assert "END" not in preview and "END" in full
    assert (tmp_path / "demo.py").read_bytes() == content.encode()


@pytest.mark.parametrize("tool", ["write_file", "edit_file"])
@pytest.mark.parametrize("answers,approved", [
    (["y"], True), (["n"], False), ([""], False), (["v", "n"], False), (["v", "y"], True),
])
def test_large_change_stats_and_approval(tmp_path, terminal, tool, answers, approved):
    invoke, prompt, output, changes = terminal
    prompt.side_effect = answers
    path = tmp_path / "demo.py"
    # 变更正文与文件头可能有同样的前缀，不应漏计。
    old = "-- old\n" + "".join(f"old_{i:03}\n" for i in range(40))
    new = "++ new\n" + "".join(f"new_{i:03}\n" for i in range(60))
    path.write_bytes(old.encode())
    args = {"content": new} if tool == "write_file" else {"old_string": old, "new_string": new}
    invoke(tool, path=path.name, **args)
    shown = output.getvalue()
    preview = shown.split("[v]")[0]
    assert "+61 行   -41 行   1 个修改区块" in preview
    assert "--- old" in preview and "+++ new" in preview
    assert "old_020" not in preview and "new_030" not in preview
    assert ("new_030" in shown) == ("v" in answers)
    assert prompt.call_count == len(answers)
    if approved:
        assert path.read_bytes() == new.encode()
        changes.undo()
    assert path.read_bytes() == old.encode()


def test_many_hunks_sample_first_and_last_only(tmp_path, terminal):
    invoke, prompt, output, _ = terminal
    prompt.return_value = "n"
    lines = [f"line_{i:03}\n" for i in range(500)]
    path = tmp_path / "demo.py"
    path.write_bytes("".join(lines).encode())
    for i in range(0, 500, 10):
        lines[i] = f"changed_{i:03}\n"
    invoke("write_file", path=path.name, content="".join(lines))
    shown = output.getvalue()
    assert "+50 行   -50 行   50 个修改区块" in shown
    assert "省略中间 48 个区块" in shown
    assert "changed_000" in shown and "changed_490" in shown
    assert "changed_250" not in shown
    assert len(shown.splitlines()) < 30


def test_small_edit_to_large_file_shows_full_diff(tmp_path, terminal):
    invoke, prompt, output, _ = terminal
    prompt.return_value = "n"
    path = tmp_path / "demo.py"
    path.write_bytes("".join(f"line_{i:03}\n" for i in range(500)).encode())
    invoke("edit_file", path=path.name, old_string="line_250", new_string="changed")
    shown = output.getvalue()
    assert "已折叠" not in shown and "查看完整 Diff" not in shown
    assert " line_249\n-line_250\n+changed\n line_251" in shown
