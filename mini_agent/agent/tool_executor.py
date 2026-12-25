from pathlib import Path

from openai.types.chat import ChatCompletionToolMessageParam

from mini_agent.llm.schemas import ToolCall
from mini_agent.tools.arguments import parse_tool_arguments
from mini_agent.tools.exceptions import ToolError, ToolInputError
from mini_agent.tools.read_file import read_file


def execute_tool_call(
    call: ToolCall,
    *,
    workspace: Path,
) -> ChatCompletionToolMessageParam:
    """执行一次工具调用，并构造返回给模型的工具消息。"""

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

        # 工作区由 Agent 提供，模型无权指定
        content = read_file(path, workspace=workspace)

    except ToolError as exc:
        # 将可预期的工具错误反馈给模型，允许模型后续修正
        content = f"工具执行失败：{exc}"

    # 无论成功还是失败，都要关联原始工具调用的 ID
    return {
        "role": "tool",
        "tool_call_id": call.id,
        "content": content,
    }