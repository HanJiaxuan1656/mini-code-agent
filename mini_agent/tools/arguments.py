# 解析模型返回的工具参数
import json

from mini_agent.tools.exceptions import ToolInputError


def parse_tool_arguments(arguments: str) -> dict[str, object]:
    """将模型返回的工具参数解析为 Python 字典。"""

    try:
        # 模型返回的 arguments 是 JSON 字符串
        data = json.loads(arguments)

    except json.JSONDecodeError as exc:
        # 将 JSON 解析异常转换为项目统一的工具输入异常
        raise ToolInputError(
            "工具参数不是有效的 JSON。"
        ) from exc

    # JSON 解析成功，也可能得到列表、数字或 null
    # 工具的参数必须是一个 JSON 对象
    if not isinstance(data, dict):
        raise ToolInputError(
            "工具参数必须是 JSON 对象。"
        )

    return data