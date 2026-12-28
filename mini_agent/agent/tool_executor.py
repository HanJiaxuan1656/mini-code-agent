from pathlib import Path

from openai.types.chat import ChatCompletionToolMessageParam

from mini_agent.agent.events import AgentEvents
from mini_agent.llm.schemas import ToolCall
from mini_agent.tools.context import ToolContext
from mini_agent.permissions.policy import evaluate_permission
from mini_agent.permissions.schemas import (
    Action,
    Decision,
    PermissionRequest,
)
from mini_agent.tools.definitions import TOOL_REGISTRY
from mini_agent.tools.exceptions import (
    ToolError,
    ToolPermissionError,
)
from mini_agent.tools.file_change import FileChangeTool
from mini_agent.changes.manager import ChangeManager

def _authorize(
    request: PermissionRequest,
    *,
    workspace: Path,
    events: AgentEvents,
) -> Path | None:
    """统一处理权限决策，返回获得授权的目标路径。"""

    # 权限模块负责检查工作区边界、敏感文件和操作类型。
    # 它不直接与用户交互。
    result = evaluate_permission(
        request,
        workspace=workspace,
    )

    # 明确禁止的操作直接拒绝，不允许模型或用户临时放行。
    if result.decision == Decision.DENY:
        raise ToolPermissionError(result.reason)

    # 需要授权的操作由交互层向用户询问。
    if result.decision == Decision.ASK:

        allowed = events.confirm_permission(
            request,
            result,
        )

        # 只有明确返回 True 才认为授权成功。
        if allowed is not True:
            raise ToolPermissionError(
                "用户未授权本次操作。"
            )

        # 用户思考期间，文件或符号链接可能发生变化。
        # 再次检查请求，确认实际目标和权限决策没有改变。
        checked = evaluate_permission(
            request,
            workspace=workspace,
        )

        if checked != result:
            raise ToolPermissionError(
                "授权期间目标或权限发生变化，请重新请求。"
            )

    elif result.decision != Decision.ALLOW:
        # 防止未来增加新的决策类型后，
        # 执行器因为没有处理而意外放行。
        raise ToolPermissionError(
            "无法识别权限决策。"
        )

    # 当前操作已被直接允许，或者已经获得用户授权。
    return result.target

def _prepare_write_target(
    request: PermissionRequest,
    *,
    workspace: Path,
    events: AgentEvents,
) -> Path:
    """检查写入目标，并取得准备修改方案需要的读取权限。"""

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

    # 准备文件快照前，仍然需要满足读取权限。
    read_request = PermissionRequest(
        action=Action.READ,
        path=request.path,
    )

    read_target = _authorize(
        read_request,
        workspace=workspace,
        events=events,
    )

    if read_target != result.target:
        raise ToolPermissionError(
            "读取目标与写入目标不一致。"
        )

    return result.target

def execute_tool_call(
    call: ToolCall,
    *,
    workspace: Path,
    events: AgentEvents | None = None,
    changes: ChangeManager | None = None,
) -> ChatCompletionToolMessageParam:
    """统一完成工具参数校验、权限检查、执行和结果回传。"""

    # 没有提供交互对象时使用默认实现。
    # 默认实现无法确认权限，因此 ASK 操作会被拒绝。
    if events is None:
        events = AgentEvents()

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

        # 写入操作先检查目标和读取权限，生成 Diff 后再确认写入。
        if request.action == Action.WRITE:
            if not isinstance(tool, FileChangeTool):
                raise ToolPermissionError(
                    "写入工具必须经过文件修改审批流程。"
                )

            target = _prepare_write_target(
                request,
                workspace=workspace,
                events=events,
            )

        else:
            target = _authorize(
                request,
                workspace=workspace,
                events=events,
            )

        # 第四步：只有获得授权后，才通知 CLI 工具即将执行。
        events.on_tool_started(
            call.name,
            tool.summary(),
        )

        # 第五步：为本次工具调用创建独立的运行时上下文。
        # 运行时上下文由程序构造，不允许模型通过工具参数指定。
        context = ToolContext(
            workspace=workspace,
            target=target,
            events=events,
            changes=changes,
        )

        # 第六步：将上下文交给具体工具。
        # 每个工具根据自己的职责使用需要的信息。
        content = tool.execute(
            context=context,
        )

    except ToolError as exc:
        # 参数错误、权限错误和工具执行错误都属于 ToolError。
        # 它们只导致当前工具调用失败，不中断同批其他调用。
        error = str(exc)

        events.on_tool_finished(
            call.name,
            error,
        )

        # 权限拒绝也需要返回给模型，
        # 模型可以根据失败原因调整后续操作。
        content = f"工具执行失败：{error}"

    else:
        # 参数校验、权限检查和实际执行全部成功后，
        # 才向 CLI 报告工具执行成功。
        events.on_tool_finished(
            call.name,
            None,
        )

    # 无论成功还是失败，都必须保留原始调用 ID。
    # 模型通过 tool_call_id 将结果与请求对应起来。
    return {
        "role": "tool",
        "tool_call_id": call.id,
        "content": content,
    }