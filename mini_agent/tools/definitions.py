from openai.types.chat import (
    ChatCompletionFunctionToolParam,
    ChatCompletionToolUnionParam,
)

from typing import Final


# 提供给模型的工具描述。
# workspace 不暴露给模型，由 Agent 程序统一控制。
READ_FILE_TOOL: Final[ChatCompletionFunctionToolParam] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": (
            "读取工作区内的 UTF-8 文本文件。"
            "path 必须是相对于工作区根目录的相对路径。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对于工作区根目录的文件路径。",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}


# 当前可以提供给模型的全部工具。
# 后续新增工具时，在这里继续加入对应定义。
TOOL_DEFINITIONS: Final[list[ChatCompletionToolUnionParam]] = [
    READ_FILE_TOOL,
]