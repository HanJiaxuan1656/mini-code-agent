"""S20 任务清单、工具校验和版本证据。"""
import asyncio
import json

import pytest

from mini_agent.agent.completion import check_completion
from mini_agent.agent.hooks import ToolHooks, read_only
from mini_agent.agent.state import TurnState
from mini_agent.agent.todo import (
    TodoDraft, TodoError, TodoManager, TodoStatus, TodoUpdate, VerificationRequirement,
)
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.execution.schemas import ExecutionResult
from mini_agent.llm.schemas import ToolCall
from mini_agent.permissions.policy import evaluate_permission
from mini_agent.permissions.schemas import Action, Decision, PermissionRequest
from mini_agent.tools.definitions import TOOL_DEFINITIONS


def test_atomic_create_and_update():
    manager = TodoManager()
    draft = TodoDraft("分析", "找到错误")
    with pytest.raises(TodoError):
        manager.create([draft, TodoDraft(" ", "无效")])
    assert manager.list_items() == ()
    first, second = manager.create([draft, TodoDraft("修复", "完成写入")])
    assert (first.id, second.id) == (1, 2)

    start = TodoUpdate(1, TodoStatus.IN_PROGRESS)
    next_task = TodoUpdate(2, TodoStatus.IN_PROGRESS)
    finish = TodoUpdate(1, TodoStatus.COMPLETED)
    for batch in ([start, TodoUpdate(99, TodoStatus.IN_PROGRESS)],
                  [start, finish], [start, next_task], [finish]):
        with pytest.raises(TodoError):
            manager.update(batch)
        assert manager.list_items() == (first, second)

    manager.update([start])
    # 只检查整批更新后的活动任务数量，不依赖模型提交的先后顺序。
    manager.update([next_task, finish])
    assert [t.status for t in manager.list_items()] == ["completed", "in_progress"]
    with pytest.raises(TodoError):
        manager.update([TodoUpdate(2, TodoStatus.BLOCKED, "  ")])
    manager.update([TodoUpdate(2, TodoStatus.BLOCKED, "等待授权")])
    assert not manager.has_actionable_items() and not manager.is_complete()
    manager.update([next_task])
    assert manager.list_items()[1].blocked_reason is None


def test_unavailable_work_can_be_blocked_before_start_or_after_correction():
    state = TurnState()
    state.todos.create([TodoDraft("文档", "已写入"), TodoDraft("清理", "文件已删除")])
    with pytest.raises(TodoError, match="阻塞原因"):
        state.todos.update([TodoUpdate(2, TodoStatus.BLOCKED)])
    state.todos.update([TodoUpdate(1, TodoStatus.IN_PROGRESS), TodoUpdate(2, TodoStatus.BLOCKED, "无删除工具")])
    assert check_completion(state).should_continue
    state.todos.update([TodoUpdate(1, TodoStatus.COMPLETED)])
    check = check_completion(state)
    assert not check.satisfied and not check.should_continue and check.outcome == "部分完成"
    assert check.accepted_ids == (1,) and "无删除工具" in check.summary(state)
    assert "无删除工具" not in check.reminder()
    state.todos.update([TodoUpdate(1, TodoStatus.BLOCKED, "等待确认")])
    blocked = check_completion(state)
    assert not blocked.should_continue and blocked.outcome == "尚未完成"
    with pytest.raises(TodoError, match="不能从"):
        state.todos.update([TodoUpdate(1, TodoStatus.COMPLETED)])


def test_todo_tool_schema_and_read_only_policy(tmp_path):
    state = TurnState()

    def invoke(name, **args):
        message = asyncio.run(execute_tool_call(
            ToolCall("id", name, json.dumps(args)), workspace=tmp_path,
            state=state, hooks=ToolHooks(before=read_only),
        ))
        assert message["tool_call_id"] == "id"
        return message["content"]

    draft = dict(content="验证", completion_criteria="测试通过", verification="tests")
    missing = dict(content="分析", completion_criteria="说明原因")
    assert "缺少必填参数：items.1.verification" in invoke("todo_create", items=[draft, missing])
    assert state.todos.list_items() == ()
    assert "工具执行失败" in invoke("todo_create", items=[dict(draft, id=1)])
    assert "工具执行失败" in invoke("todo_create", items=[dict(draft, verification="fake")])
    assert "工具执行失败" in invoke("todo_create", items=[draft] * 21)
    created = json.loads(invoke("todo_create", items=[draft, draft]))
    assert [item["id"] for item in created] == [1, 2]
    assert "不能从" in invoke("todo_update", updates=[dict(id=1, status="completed")])
    change = dict(id=1, status="in_progress")
    assert "工具执行失败" in invoke("todo_update", updates=[dict(change, verification="none")])
    assert "工具执行失败" in invoke("todo_update", updates=[dict(change, id=True)])
    updated = json.loads(invoke("todo_update", updates=[change]))
    assert updated == [dict(created[0], status="in_progress")]
    assert json.loads(invoke("todo_list")) == [*updated, created[1]]
    request = PermissionRequest(Action.TODO, path="test.py")
    assert evaluate_permission(request, workspace=tmp_path).decision == Decision.DENY


def test_todo_schema_requires_explicit_verification():
    schema = next(tool["function"]["parameters"] for tool in TOOL_DEFINITIONS
                  if tool["function"]["name"] == "todo_create")
    item = schema["$defs"]["TodoCreateInput"]
    assert "verification" in item["required"]
    assert "default" not in item["properties"]["verification"]


@pytest.mark.parametrize("requirement", ["none", "tests", "change_and_tests"])
def test_completed_todo_rechecked_after_every_change(requirement):
    state = TurnState()
    assert check_completion(state).satisfied
    state.todos.create([TodoDraft("检查", "核对结果", VerificationRequirement(requirement))])
    state.todos.update([TodoUpdate(1, TodoStatus.IN_PROGRESS)])
    state.todos.update([TodoUpdate(1, TodoStatus.COMPLETED)])
    assert check_completion(state).satisfied == (requirement == "none")
    passed = ExecutionResult(0, "", "", False, 0.1)
    state.verification.record_test(passed)
    assert check_completion(state).satisfied == (requirement != "change_and_tests")
    state.verification.record_change()
    assert check_completion(state).satisfied == (requirement == "none")
    state.verification.record_test(passed)
    assert check_completion(state).satisfied
    # 相同版本后续失败、未收集或超时，不能沿用旧的通过记录。
    for code, timeout in [(1, False), (5, False), (None, True)]:
        state.verification.record_test(passed)
        state.verification.record_test(ExecutionResult(code, "passed", "", timeout, 0.2))
        check = check_completion(state)
        assert check.satisfied == (requirement == "none")
        assert bool(check.warnings) == (requirement == "none")
        assert check.should_continue == (requirement != "none")
