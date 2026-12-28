from typing import Final

from openai.types.chat import ChatCompletionToolUnionParam

from mini_agent.tools.glob import GlobTool
from mini_agent.tools.list_directory import ListDirectoryTool
from mini_agent.tools.read_file import ReadFileTool
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tools.grep import GrepTool


# 集中注册允许模型调用的工具类。
TOOL_REGISTRY: Final = ToolRegistry(
    ReadFileTool,
    ListDirectoryTool,
    GlobTool,
    GrepTool,
)


# 启动时根据工具类生成模型需要的 JSON Schema。
TOOL_DEFINITIONS: Final[list[ChatCompletionToolUnionParam]] = (
    TOOL_REGISTRY.definitions()
)