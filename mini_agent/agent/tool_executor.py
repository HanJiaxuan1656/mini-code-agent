from pathlib import Path

from openai.types.chat import ChatCompletionToolMessageParam

from mini_agent.llm.schemas import ToolCall
from mini_agent.tools.arguments import parse_tool_arguments
from mini_agent.tools.exceptions import ToolError, ToolInputError
from mini_agent.tools.read_file import read_file
from mini_agent.agent.events import AgentEvents


def execute_tool_call(
    call: ToolCall,
    *,
    workspace: Path,
    events: AgentEvents | None = None,
) -> ChatCompletionToolMessageParam:
    """执行工具，将状态通知调用方，将协议消息返回给模型。"""

    if events is None:
        events = AgentEvents()

    try:
        # 将模型返回的 JSON 字符串解析为 Python 字典
        arguments = parse_tool_arguments(call.arguments)

        # 当前只允许调用已经实现的 read_file 工具
        if call.name != "read_file":
            raise ToolInputError(f"未知工具：{call.name}")

        # 只允许模型提供 path 参数，拒绝缺失或额外的参数
        if set(arguments) != {"path"}:
            raise ToolInputError(
                "read_file 工具只接受一个 path 参数。"
            )

        path = arguments["path"]

        # 检查参数类型，防止错误类型进入实际工具函数
        if not isinstance(path, str):
            raise ToolInputError("path 参数必须是字符串。")

        # 只传递通过类型检查的路径，不把文件正文交给展示层。
        events.on_tool_started(call.name, path)
        content = read_file(path, workspace=workspace)

    except ToolError as exc:
        # 参数校验失败时也会走到这里，可能没有对应的开始通知。
        error = str(exc)
        events.on_tool_finished(call.name, error)
        content = f"工具执行失败：{error}"

    else:
        events.on_tool_finished(call.name, None)

    return {
        "role": "tool",
        "tool_call_id": call.id,
        "content": content,
    }