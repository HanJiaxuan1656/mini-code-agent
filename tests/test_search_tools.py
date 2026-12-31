"""S14 从工具执行器入口验证真实临时文件与授权流程，不请求模型。"""
import asyncio
import json
import sys
from io import StringIO
from unittest.mock import Mock

import pytest
from rich.console import Console

from mini_agent.agent.events import AgentEvents
from mini_agent.agent.hooks import ToolHooks
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.cli.display import TurnDisplay
from mini_agent.llm.schemas import ToolCall
from mini_agent.llm.usage import SessionUsage
from mini_agent.permissions.manager import PermissionManager
from mini_agent.permissions.schemas import Action, ReadScope
from mini_agent.tools import grep, traversal
from mini_agent.tools.read_file import MAX_READ_CHARS


def invoke(root, name, events=None, **args):
    call = ToolCall("search", name, json.dumps(args))
    result = asyncio.run(execute_tool_call(call, workspace=root, events=events))
    assert result["role"] == "tool" and result["tool_call_id"] == call.id
    return result["content"]


def test_list_depth_and_visibility(tmp_path):
    for folder in ("src", ".git", ".venv"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "test.py").touch()
    (tmp_path / ".env").touch()
    (tmp_path / "config.yaml").touch()
    shallow = invoke(tmp_path, "list_directory")
    assert "[DIR]  src/" in shallow and "[FILE] config.yaml" in shallow
    assert "test.py" not in shallow
    deep = invoke(tmp_path, "list_directory", max_depth=2)
    assert "src/test.py" in deep
    for hidden in (".git", ".venv", ".env"):
        assert hidden not in deep


def test_glob_matches_under_start_and_returns_workspace_paths(tmp_path):
    (tmp_path / "src/api").mkdir(parents=True)
    for name in ("app.py", "src/main.py", "src/api/auth.py", "src/api/data.md"):
        (tmp_path / name).touch()
    paths = invoke(tmp_path, "glob", path="src", pattern="**/*.py")
    assert set(paths.splitlines()) == {"src/main.py", "src/api/auth.py"}
    assert invoke(tmp_path, "glob", path="src", pattern="*.py") == "src/main.py"


@pytest.mark.parametrize(("tool", "args"), [
    ("list_directory", {"max_depth": 6}),
    ("glob", {"pattern": "../*.py"}),
    ("grep", {"pattern": "   "}),
    ("read_file", {"path": "main.py", "offset": 0}),
    ("read_file", {"path": "main.py", "limit": 501}),
])
def test_invalid_search_arguments(tmp_path, tool, args):
    (tmp_path / "main.py").touch()
    assert invoke(tmp_path, tool, **args).startswith("工具执行失败")


def test_range_on_large_file_keeps_line_numbers(tmp_path):
    (tmp_path / "data.md").write_bytes(("甲乙丙\r\n" * 8000 + "末行").encode())
    assert "文件过大" in invoke(tmp_path, "read_file", path="data.md")
    assert invoke(tmp_path, "read_file", path="data.md", offset=8000, limit=2) == (
        "8000 | 甲乙丙\n8001 | 末行"
    )
    assert "超出文件范围" in invoke(tmp_path, "read_file", path="data.md", offset=8002)


def test_grep_literal_case_and_invalid_encoding(tmp_path):
    (tmp_path / "bad.md").write_bytes(b"\xff")
    (tmp_path / "src.py").write_text("axb\nA.B\n", encoding="utf-8")
    output = invoke(tmp_path, "grep", pattern="a.b", ignore_case=True)
    assert "src.py:2: A.B" in output and "axb" not in output
    assert "跳过 1" in output
    assert "没有匹配项" in invoke(tmp_path, "grep", pattern="a.b")


def test_grep_single_file_matches_only_that_path_and_obeys_limits(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/README.md").write_bytes(b"intro\nStats -q\nstats -m\n")
    (tmp_path / "other.md").write_bytes(b"stats")
    monkeypatch.setattr(traversal, "MAX_RESULTS", 1)
    output = invoke(tmp_path, "grep", path="docs/README.md", pattern="stats", ignore_case=True)
    assert "docs/README.md:2: Stats -q" in output and "限制" in output
    assert "other.md" not in output and "stats -m" not in output and "搜索 1 个文件" in output


def test_grep_single_file_reuses_read_grant_but_never_list_only_hook(tmp_path):
    (tmp_path / "config.yaml").write_bytes(b"value: 42")
    permissions, events = PermissionManager(), Mock(spec=AgentEvents)
    events.confirm_permission.return_value = ReadScope.TASK
    call = ToolCall("search", "grep", '{"path":"config.yaml","pattern":"value"}')
    options = dict(workspace=tmp_path, events=events, permissions=permissions)
    listing = ToolHooks(before=lambda action: action == Action.LIST)
    assert "不允许" in asyncio.run(execute_tool_call(call, hooks=listing, **options))["content"]
    events.confirm_permission.assert_not_called()
    assert "value: 42" in asyncio.run(execute_tool_call(call, **options))["content"]
    read = ToolCall("read", "read_file", '{"path":"config.yaml"}')
    assert asyncio.run(execute_tool_call(read, **options))["content"] == "value: 42"
    events.confirm_permission.assert_called_once()
    events.confirm_batch_read.assert_not_called()
    permissions.begin_task()
    events.confirm_permission.return_value = None
    assert "未授权" in asyncio.run(execute_tool_call(call, **options))["content"]


@pytest.mark.parametrize("name,reason", [
    (".env", "敏感文件"), ("../outside.py", "工作区以外"), ("not-found.md", "不存在"),
    ("data.md", "UTF-8"),
])
def test_explicit_grep_errors_are_not_no_matches(tmp_path, name, reason):
    (tmp_path / ".env").write_bytes(b"secret")
    (tmp_path / "data.md").write_bytes(b"\xff")
    result = invoke(tmp_path, "grep", path=name, pattern="secret")
    assert "工具执行失败" in result and reason in result and "没有匹配项" not in result


@pytest.mark.parametrize(("interactive", "answer", "allowed"), [
    (True, "y", True), (True, "n", False), (False, "y", False),
])
def test_grep_batch_approval(tmp_path, monkeypatch, interactive, answer, allowed):
    for name in ("main.py", "a.txt", "b.yaml", ".env"):
        (tmp_path / name).write_text("needle", encoding="utf-8")
    output = StringIO()
    events = TurnDisplay(Console(file=output, width=200, force_terminal=True, color_system=None), SessionUsage(), verbose=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: interactive)
    prompt = Mock(return_value=answer)
    monkeypatch.setattr("mini_agent.cli.input.TerminalInput.read_approval", prompt)
    # 记录真实读取，避免只检查最终输出而漏掉提前读取。
    reader = Mock(wraps=grep.iter_checked_lines)
    monkeypatch.setattr(grep, "iter_checked_lines", reader)
    result = invoke(tmp_path, "grep", events, pattern="needle")
    assert prompt.call_count == int(interactive)
    if interactive:
        assert "a.txt" in output.getvalue() and "b.yaml" in output.getvalue()
    assert ".env" not in result + output.getvalue()
    assert "main.py:1: needle" in result
    names = [c.args[0].name for c in reader.call_args_list]
    assert names[0] == "main.py"
    assert sorted(names[1:]) == (["a.txt", "b.yaml"] if allowed else [])
    for name in ("a.txt", "b.yaml"):
        assert (f"{name}:1: needle" in result) == allowed


def test_batch_too_large_never_reads(tmp_path, monkeypatch):
    for i in range(grep.MAX_BATCH_FILES + 1):
        (tmp_path / f"{i}.txt").touch()
    events = Mock(spec=AgentEvents)
    reader = Mock()
    monkeypatch.setattr(grep, "iter_checked_lines", reader)
    assert "待授权文件过多" in invoke(tmp_path, "grep", events, pattern="abc")
    events.confirm_batch_read.assert_not_called()
    reader.assert_not_called()


def test_stop_before_extra_approval(tmp_path, monkeypatch):
    monkeypatch.setattr(traversal, "MAX_RESULTS", 1)
    (tmp_path / "a.txt").touch()
    (tmp_path / "a.md").write_text("hit\nhit", encoding="utf-8")
    events = Mock(spec=AgentEvents)
    result = invoke(tmp_path, "grep", events, pattern="hit")
    assert "a.md:1:" in result and "a.md:2:" not in result
    assert "限制" in result
    events.confirm_batch_read.assert_not_called()


def test_range_progress_on_oversized_first_line(tmp_path):
    data = "prefix" + "x" * MAX_READ_CHARS + "\nnext"
    (tmp_path / "wide.md").write_text(data, encoding="utf-8")
    page = invoke(tmp_path, "read_file", path="wide.md", offset=1, limit=1)
    # 本页第一行就放不下时，应返回截断片段，不能提示从原行无限重试。
    assert "1 | prefix" in page and "截断" in page
    assert len(page) <= MAX_READ_CHARS
    assert "下一行是第 2 行" in page
    assert invoke(tmp_path, "read_file", path="wide.md", offset=2) == "2 | next"


def test_long_match_keeps_keyword_visible(tmp_path):
    data = "x" * 500 + "needle"
    (tmp_path / "wide.md").write_text(data, encoding="utf-8")
    result = invoke(tmp_path, "grep", pattern="needle")
    assert "wide.md:1:" in result and "needle" in result


def test_long_match_uses_original_position_after_casefold(tmp_path):
    # ß 转换为 ss 后，匹配位置与原文相差 500 个字符。
    data = "ß" * 500 + "Needle" + "尾" * 500
    (tmp_path / "wide.md").write_text(data, encoding="utf-8")
    result = invoke(tmp_path, "grep", pattern="needle", ignore_case=True)
    snippet = result.splitlines()[0]
    assert snippet.startswith("wide.md:1: …") and snippet.endswith("…")
    assert "Needle" in snippet


def test_range_defers_a_line_that_fits_on_a_fresh_page(tmp_path):
    data = "甲" * 7000 + "\n" + "乙" * 7000
    (tmp_path / "wide.md").write_text(data, encoding="utf-8")
    page = invoke(tmp_path, "read_file", path="wide.md", offset=1)
    assert "下一行是第 2 行" in page and "乙" not in page
    assert invoke(tmp_path, "read_file", path="wide.md", offset=2) == "2 | " + "乙" * 7000
