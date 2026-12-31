from typing import Final

from openai.types.chat import ChatCompletionToolUnionParam

from mini_agent.tools.edit_file import EditFileTool
from mini_agent.tools.glob import GlobTool
from mini_agent.tools.grep import GrepTool
from mini_agent.tools.list_directory import ListDirectoryTool
from mini_agent.tools.multi_edit import MultiEditTool
from mini_agent.tools.read_file import ReadFileTool
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tools.run_tests import RunTestsTool
from mini_agent.tools.write_file import WriteFileTool
from mini_agent.tools.todo import (
    TodoCreateTool,
    TodoListTool,
    TodoUpdateTool,
)


# 集中注册允许模型调用的工具类。
TOOL_REGISTRY: Final = ToolRegistry(
    ReadFileTool,
    ListDirectoryTool,
    GlobTool,
    GrepTool,
    WriteFileTool,
    EditFileTool,
    MultiEditTool,
    RunTestsTool,
    TodoCreateTool,
    TodoUpdateTool,
    TodoListTool,
)


TOOL_DEFINITIONS: Final[list[ChatCompletionToolUnionParam]] = (
    TOOL_REGISTRY.definitions()
)
