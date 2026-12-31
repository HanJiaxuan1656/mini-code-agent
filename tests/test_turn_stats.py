"""用可控的时钟和模型用量检查每轮与会话统计，无需网络。"""
from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console

from mini_agent.agent.completion import check_completion
from mini_agent.agent.state import TurnState
from mini_agent.agent.todo import TodoDraft, TodoStatus, TodoUpdate, VerificationRequirement
from mini_agent.cli.display import ToolStats, TurnDisplay, print_session_usage
from mini_agent.execution.schemas import ExecutionResult, pytest_summary
from mini_agent.llm.client import parse_usage
from mini_agent.llm.usage import SessionUsage


def usage(**kwargs):
    return parse_usage(SimpleNamespace(
        prompt_tokens=30, completion_tokens=5, total_tokens=35, **kwargs,
    ))


def test_turn_and_session_stats_handle_partial_cache_data():
    stream = StringIO()
    console = Console(file=stream, width=200)
    stats, tools = SessionUsage(), ToolStats()
    first = TurnDisplay(console, stats, verbose=False, tools=tools)
    stats.record_attempt(usage(prompt_tokens_details=SimpleNamespace(cached_tokens=20)))
    stats.record_duration(2.5)
    first.on_tool_duration(4)
    first.on_tool_finished("write_file", None)
    first.print_summary()
    assert "缓存命中 20，未命中 10" in stream.getvalue()
    assert "模型 2.50s · 工具执行 4.00s" in stream.getvalue()

    second = TurnDisplay(console, stats, verbose=False, tools=tools)
    stats.record_attempt(usage(prompt_cache_hit_tokens=0))
    stats.record_attempt(None, is_retry=True)
    stats.record_duration(1.25)
    second.on_tool_duration(0.5)
    second.on_tool_finished("bad", "参数无效")
    second.print_summary()
    assert second.tool_count == 1
    assert "工具成功 0，失败 1" in stream.getvalue()
    assert "已知缓存命中 0（1 次未知）" in stream.getvalue()
    assert "模型 1.25s · 工具执行 0.50s" in stream.getvalue()
    print_session_usage(console, stats, 2, tools)
    assert "已知缓存命中 20（1 次未知）" in stream.getvalue()
    assert stats.total_tokens == 70 and tools.finished == 2 and tools.failed == 1


@pytest.mark.parametrize("value", [None, -1, 31, True, "30"])
def test_unreported_or_invalid_cache_is_unknown(value):
    stream = StringIO()
    stats = SessionUsage()
    view = TurnDisplay(Console(file=stream, width=160), stats, verbose=False)
    stats.record_attempt(usage(prompt_cache_hit_tokens=value))
    view.print_summary()
    assert "缓存命中未知" in stream.getvalue()


def test_progress_only_explains_blockers_and_stale_verification():
    state = TurnState()
    state.todos.create([
        TodoDraft("测试", "通过", VerificationRequirement.TESTS),
        TodoDraft("配置", "就绪"), TodoDraft("文档", "可读"), TodoDraft("交付", "提交"),
    ])
    state.todos.update([TodoUpdate(1, TodoStatus.IN_PROGRESS)])
    state.todos.update([TodoUpdate(1, TodoStatus.COMPLETED), TodoUpdate(2, TodoStatus.IN_PROGRESS)])
    state.todos.update([TodoUpdate(2, TodoStatus.BLOCKED, "缺少配置"), TodoUpdate(3, TodoStatus.IN_PROGRESS)])
    state.verification.record_test(ExecutionResult(0, "", "", False, 0.1))
    state.verification.record_change()
    stream = StringIO()
    view = TurnDisplay(Console(file=stream, width=160), SessionUsage(), verbose=True)
    check = check_completion(state)
    view.on_todo_progress(state.todos.list_items(), check)
    text = stream.getvalue()
    assert "任务进度 1/4 · 待处理 1 · 进行中 1 · 已阻塞 1" in text
    assert "验证状态" in text and check.outcome == "尚未完成"
    assert "缺少配置" in text and "最新版本尚未验证" in text
    assert "仍在进行中" not in text and "尚未开始" not in text
    assert "尚未开始" in check.reminder()


def test_unrequired_test_failure_warns_without_undoing_progress():
    state = TurnState()
    state.todos.create([TodoDraft("运费", "说明失败原因", VerificationRequirement.NONE)])
    state.todos.update([TodoUpdate(1, TodoStatus.IN_PROGRESS)])
    state.todos.update([TodoUpdate(1, TodoStatus.COMPLETED)])
    assert not check_completion(state).warnings
    state.verification.record_test(ExecutionResult(1, "", "", False, 0.1))
    check = check_completion(state)
    assert check.satisfied and not check.should_continue and check.accepted_ids == (1,)
    assert not check.can_report_success and "全部完成" not in check.outcome
    assert "当前版本测试未通过" in check.summary(state)
    stream = StringIO()
    view = TurnDisplay(Console(file=stream, width=160), SessionUsage(), verbose=False)
    view.on_todo_progress(state.todos.list_items(), check)
    text = stream.getvalue()
    assert "任务进度 1/1" in text and "当前版本测试未通过" in text
    assert "全部完成" not in text and "已验收 1/1" not in text
    state.verification.record_change()
    assert not check_completion(state).warnings
    assert "最新版本尚未验证" in check_completion(state).test_status


def test_document_write_invalidates_tests_not_seven_checkmarks():
    state = TurnState()
    state.todos.create([TodoDraft(f"修复 {i}", "通过", VerificationRequirement.TESTS)
                        for i in range(7)] + [TodoDraft("更新 README", "文档已更新")])
    state.todos.update([TodoUpdate(1, TodoStatus.IN_PROGRESS)])
    for i in range(1, 8):
        state.todos.update([TodoUpdate(i, TodoStatus.COMPLETED), TodoUpdate(i + 1, TodoStatus.IN_PROGRESS)])
    passed = ExecutionResult(0, "", "", False, 1)
    state.verification.record_test(passed)
    state.verification.record_change()
    stale = check_completion(state)
    assert stale.accepted_ids == () and len(stale.pending) == 1
    assert len(stale.verification_issues) == 1
    stream = StringIO()
    view = TurnDisplay(Console(file=stream, width=180), SessionUsage(), verbose=True)
    view.on_todo_progress(state.todos.list_items(), stale)
    state.todos.update([TodoUpdate(8, TodoStatus.COMPLETED)])
    unverified = check_completion(state)
    assert not unverified.pending and unverified.should_continue and not unverified.satisfied
    assert "最新版本尚未验证" in unverified.reminder()
    state.verification.record_test(passed)
    final = check_completion(state)
    view.on_todo_progress(state.todos.list_items(), final)
    text = stream.getvalue()
    assert "任务进度 7/8" in text and text.count("最新版本尚未验证") == 1
    assert "任务进度 8/8" in text and "当前版本测试通过" in text and "全部完成" in text
    assert final.satisfied and len(final.accepted_ids) == 8


@pytest.mark.parametrize("line,code,reported", [
    ("63 passed in 0.18s", 0, "63 passed"),
    ("=== 1 failed, 2 passed in 0.03s ===", 1, "1 failed, 2 passed"),
    ("..... [100%]", 0, None),
    ("99 passed in 0.1s\nincomplete", 1, None),
])
def test_pytest_counts_are_optional(line, code, reported):
    summary = pytest_summary(ExecutionResult(code, line, "", False, 0.2))
    assert f"退出码 {code}" in summary
    if reported:
        assert f"pytest 报告 {reported}" in summary
    else:
        assert "pytest 报告" not in summary
