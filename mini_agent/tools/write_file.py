from typing import ClassVar

from pydantic import Field

from mini_agent.changes.content import build_write_content
from mini_agent.changes.snapshot import FileSnapshot
from mini_agent.tools.file_change import FileChangeTool


class WriteFileTool(FileChangeTool):
    """创建文件或完整覆盖已有文件。"""

    tool_name: ClassVar[str] = "write_file"

    description: ClassVar[str] = (
        "创建 UTF-8 文本文件，或使用完整内容覆盖已有文件。"
        "经确认会一并创建缺失的父目录。修改已有文件的局部内容时优先使用 edit_file。"
        "写入前需要用户确认修改差异。"
    )

    content: str = Field(
        description="需要写入文件的完整文本内容，允许为空字符串。",
    )

    def build_content(self, snapshot: FileSnapshot) -> bytes:
        return build_write_content(
            snapshot,
            content=self.content,
        )