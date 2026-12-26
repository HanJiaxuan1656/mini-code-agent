from typing import Final

from openai.types.chat import ChatCompletionToolUnionParam

from mini_agent.tools.read_file import ReadFileTool
from mini_agent.tools.registry import ToolRegistry


# 在这里集中注册程序允许调用的工具类。启动时无需知道任何一次调用的具体参数。
TOOL_REGISTRY: Final = ToolRegistry(
    ReadFileTool,
)


# 导入本模块时生成一次工具定义。Agent Loop 在启用工作区时将这份列表发给模型。
# 列表是生成时的快照，后续修改注册表不会自动更新它。
TOOL_DEFINITIONS: Final[list[ChatCompletionToolUnionParam]] = (
    TOOL_REGISTRY.definitions()
)
