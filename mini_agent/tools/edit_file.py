from typing import ClassVar

from pydantic import Field

from mini_agent.changes.content import build_edit_content
from mini_agent.changes.snapshot import FileSnapshot
from mini_agent.tools.file_change import FileChangeTool


class EditFileTool(FileChangeTool):
    """通过唯一匹配替换已有文件中的局部内容。"""

    tool_name: ClassVar[str] = "edit_file"

    description: ClassVar[str] = (
        "替换已有 UTF-8 文本文件中的一段内容。"
        "old_string 必须与原文件内容匹配，并且只能出现一次。"
        "如果存在多处匹配，请提供更多上下文。"
        "先读取目标文件。同一文件多处修改优先用 multi_edit。"
        "写入前需要用户确认修改差异。"
    )

    old_string: str = Field(
        min_length=1,
        description="需要替换的原始文本，包含原有缩进和必要上下文。",
    )

    new_string: str = Field(
        description="替换后的文本，传入空字符串表示删除匹配内容。",
    )

    def build_content(self, snapshot: FileSnapshot) -> bytes:
        return build_edit_content(
            snapshot,
            old_string=self.old_string,
            new_string=self.new_string,
        )
