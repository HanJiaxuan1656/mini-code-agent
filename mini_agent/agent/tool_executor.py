from pathlib import Path

from openai.types.chat import ChatCompletionToolMessageParam

from mini_agent.agent.events import AgentEvents
from mini_agent.llm.schemas import ToolCall
from mini_agent.tools.definitions import TOOL_REGISTRY
from mini_agent.tools.exceptions import ToolError


def execute_tool_call(
    call: ToolCall,
    *,
    workspace: Path,
    events: AgentEvents | None = None,
) -> ChatCompletionToolMessageParam:
    """通过工具注册表执行模型请求的工具调用。"""

    # 离线调用可以省略展示对象。默认的事件方法留空，后面仍可统一发送通知。
    if events is None:
        events = AgentEvents()

    try:
        # prepare() 返回已校验的工具实例。校验失败会直接跳到 except，
        # 因此这次调用会有失败通知，但不会触发开始通知或执行文件操作。
        tool = TOOL_REGISTRY.prepare(
            name=call.name,
            arguments=call.arguments,
        )

        # CLI 只接收工具选出的摘要，例如文件路径。完整参数留给工具实例。
        events.on_tool_started(
            call.name,
            tool.summary(),
        )

        # 实例已经保存本次调用的参数，执行器只需额外提供工作区。
        content = tool.execute(
            workspace=workspace,
        )

    except ToolError as exc:
        # 同一条可预期的错误有两个接收方。CLI 展示失败原因，
        # 模型在下一步收到带调用 ID 的工具消息，可以据此调整请求。
        error = str(exc)

        events.on_tool_finished(
            call.name,
            error,
        )

        content = f"工具执行失败：{error}"

    else:
        # try 正常结束才报告成功。即使读到的文件正文含有“失败”字样也不影响判断。
        events.on_tool_finished(
            call.name,
            None,
        )

    # 同一步可能多次调用同名工具，模型用 tool_call_id 匹配每个请求与结果。
    return {
        "role": "tool",
        "tool_call_id": call.id,
        "content": content,
    }
