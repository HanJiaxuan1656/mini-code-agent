import os
from inspect import isawaitable
from pathlib import Path
from time import perf_counter

from openai.types.chat import ChatCompletionToolMessageParam

from mini_agent.agent.events import AgentEvents
from mini_agent.agent.hooks import ToolHooks, ToolOutcome
from mini_agent.agent.state import TurnState
from mini_agent.changes.manager import ChangeManager
from mini_agent.execution.schemas import ExecutionPlan, Executor, build_test_plan
from mini_agent.llm.schemas import ToolCall
from mini_agent.permissions.manager import PermissionManager
from mini_agent.permissions.policy import evaluate_permission
from mini_agent.permissions.schemas import (
    Action,
    Decision,
    PermissionRequest,
    ReadScope,
)
from mini_agent.tools.context import ToolContext
from mini_agent.tools.definitions import TOOL_REGISTRY
from mini_agent.tools.exceptions import (
    ToolError,
    ToolPermissionError,
)
from mini_agent.tools.file_change import FileChangeTool
from mini_agent.tools.run_tests import RunTestsTool


def _authorize(
    request: PermissionRequest,
    *,
    workspace: Path,
    events: AgentEvents,
    permissions: PermissionManager,
) -> Path | None:
    """统一处理权限决策，返回获得授权的目标路径。"""

    result = evaluate_permission(request, workspace=workspace)
    if result.decision == Decision.DENY:
        raise ToolPermissionError(result.reason)
    if result.decision == Decision.ALLOW:
        return result.target

    if (
        result.decision != Decision.ASK
        or request.action != Action.READ
        or result.target is None
    ):
        raise ToolPermissionError("无法确认本次读取权限。")

    if permissions.is_approved(request, result, workspace=workspace):
        return result.target

    scope = events.confirm_permission(request, result)
    if not isinstance(scope, ReadScope):
        raise ToolPermissionError("用户未授权本次操作。")

    # 只有授权期间目标和权限都未发生变化，才能保存这次授权。
    checked = evaluate_permission(request, workspace=workspace)
    if checked != result:
        raise ToolPermissionError("授权期间目标或权限发生变化，请重新请求。")

    permissions.remember(request, checked, scope, workspace=workspace)
    return checked.target


def _prepare_write_target(
    request: PermissionRequest,
    *,
    workspace: Path,
    events: AgentEvents,
    permissions: PermissionManager,
) -> tuple[Path, bool]:
    """返回已检查的写入目标及其存在状态，仅为已有文件申请读取权限。"""

    result = evaluate_permission(
        request,
        workspace=workspace,
    )

    if result.decision == Decision.DENY:
        raise ToolPermissionError(result.reason)

    # WRITE 必须留到生成 Diff 后由用户确认。
    if result.decision != Decision.ASK or result.target is None:
        raise ToolPermissionError(
            "无法确认写入目标或权限。"
        )

    # 只有明确不存在才走新建流程，访问失败不能当作文件不存在。
    try:
        result.target.lstat()
    except FileNotFoundError:
        return result.target, False
    except OSError as exc:
        raise ToolPermissionError("无法确认写入目标的状态。") from exc

    read_request = PermissionRequest(
        action=Action.READ,
        path=request.path,
        for_write_preview=True,
    )

    read_target = _authorize(
        read_request,
        workspace=workspace,
        events=events,
        permissions=permissions,
    )

    if read_target != result.target:
        raise ToolPermissionError(
            "读取目标与写入目标不一致。"
        )

    return result.target, True


def _authorize_test_run(
    request: PermissionRequest,
    *,
    workspace: Path,
    events: AgentEvents,
    state: TurnState | None,
) -> ExecutionPlan:
    if state is not None and state.verification.test_declined:
        raise ToolPermissionError("本轮未获测试执行授权，请勿重复请求。")

    result = evaluate_permission(request, workspace=workspace)
    if result.decision != Decision.ASK or result.target is None:
        raise ToolPermissionError(result.reason)

    plan = build_test_plan(result.target)
    try:
        before = plan.cwd.stat()
    except OSError as exc:
        raise ToolPermissionError("无法核对测试工作区。") from exc

    if events.confirm_execution(plan) is not True:
        if state is not None:
            state.verification.test_declined = True
        raise ToolPermissionError("未获本次执行授权，未运行测试。")

    # 等待审批期间，路径可能被重定向，或同名目录被另一个目录替换。
    checked = evaluate_permission(request, workspace=workspace)
    try:
        if checked != result or not os.path.samestat(before, plan.cwd.stat()):
            raise ToolPermissionError("审批期间测试工作区或权限发生变化。")
    except OSError as exc:
        raise ToolPermissionError("无法复查测试工作区。") from exc
    return plan


async def execute_tool_call(
    call: ToolCall,
    *,
    workspace: Path,
    events: AgentEvents | None = None,
    hooks: ToolHooks | None = None,
    state: TurnState | None = None,
    changes: ChangeManager | None = None,
    permissions: PermissionManager | None = None,
    executor: Executor | None = None,
) -> ChatCompletionToolMessageParam:
    """统一完成工具参数校验、权限检查、执行和结果回传。"""

    # 没有提供交互对象时使用默认实现。
    # 默认实现无法确认权限，因此 ASK 操作会被拒绝。
    if events is None:
        events = AgentEvents()

    if permissions is None:
        permissions = PermissionManager()

    if hooks is None:
        hooks = ToolHooks()

    # 参数错误和提前拒绝也会产生结果，但不会发出开始通知。
    started_at = perf_counter()
    started = False
    try:
        # 第一步：查找工具、解析 JSON、校验参数，
        # 最终得到保存了本次调用参数的工具实例。
        tool = TOOL_REGISTRY.prepare(
            name=call.name,
            arguments=call.arguments,
        )

        # 第二步：由具体工具描述自己希望执行的操作。
        # 执行器不需要根据工具名称分别编写判断逻辑。
        request = tool.permission_request()

        # 第三步：任务限制只能收紧权限，通过后仍要走原有审批流程。
        hooks.check(request.action)

        plan = None
        write_target_existed = None
        if request.action == Action.EXECUTE:
            if not isinstance(tool, RunTestsTool) or executor is None:
                raise ToolPermissionError("未启用该执行工具。")
            plan = _authorize_test_run(
                request, workspace=workspace, events=events, state=state,
            )
            target = plan.cwd

        # 写入操作先检查目标和读取权限，生成 Diff 后再确认写入。
        elif request.action == Action.WRITE:
            if not isinstance(tool, FileChangeTool):
                raise ToolPermissionError(
                    "写入工具必须经过文件修改审批流程。"
                )

            target, write_target_existed = _prepare_write_target(
                request,
                workspace=workspace,
                events=events,
                permissions=permissions,
            )

        else:
            target = _authorize(
                request,
                workspace=workspace,
                events=events,
                permissions=permissions,
            )

        # 第四步：初步检查通过后通知 CLI。文件写入仍需在工具内确认 Diff。
        events.on_tool_started(
            call.name,
            tool.summary(),
        )
        started = True

        # 第五步：为本次工具调用创建独立的运行时上下文。
        # 运行时上下文由程序构造，不允许模型通过工具参数指定。
        context = ToolContext(
            workspace=workspace,
            target=target,
            events=events,
            state=state,
            changes=changes,
            permissions=permissions,
            test_plan=plan,
            executor=executor if plan is not None else None,
            write_target_existed=write_target_existed,
        )

        # 现有文件工具同步返回，子进程工具在同一个事件循环中等待。
        output = tool.execute(context=context)
        content = await output if isawaitable(output) else output

    except ToolError as exc:
        # 可预期的工具错误只影响当前调用。
        error = str(exc)
        error_type = type(exc).__name__
        content = f"工具执行失败：{error}"

    else:
        error = None
        error_type = None
    finally:
        # 审批可能早于 on_tool_started，参数错误和中断也需要计时。
        events.on_tool_duration(perf_counter() - started_at)

    # 一次调用只发一次结束通知。后置 Hook 只收到摘要，不含工具正文。
    events.on_tool_finished(call.name, error)
    hooks.notify(
        ToolOutcome(
            call_id=call.id,
            name=call.name,
            started=started,
            error_type=error_type,
        )
    )

    # 无论成功还是失败，都必须保留原始调用 ID。
    # 模型通过 tool_call_id 将结果与请求对应起来。
    return {
        "role": "tool",
        "tool_call_id": call.id,
        "content": content,
    }
