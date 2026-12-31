from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from mini_agent.changes.content import build_multi_edit_content
from mini_agent.changes.snapshot import FileSnapshot
from mini_agent.tools.file_change import FileChangeTool


class TextEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    old_string: str = Field(min_length=1, description="在当前草稿中唯一匹配的原文。")
    new_string: str = Field(description="替换文本，空字符串表示删除该片段。")


class MultiEditTool(FileChangeTool):
    """一次工具调用只修改一个已有文件，共用一次 Diff 审批与撤销。"""

    tool_name: ClassVar[str] = "multi_edit"
    description: ClassVar[str] = (
        "批量编辑同一已有 UTF-8 文件，适合一次修改多处。先读取原文。"
        "按数组顺序在内存中替换，每项 old_string 必须在上一步结果中唯一匹配。"
        "任一项失败整批不写入；全部成功后只审批一次合并 Diff。"
    )

    edits: list[TextEdit] = Field(min_length=1, max_length=20, description="顺序执行的替换列表。")

    def summary(self) -> str:
        return f"{self.path!r}, {len(self.edits)} 处替换"

    def build_content(self, snapshot: FileSnapshot) -> bytes:
        edits = [(edit.old_string, edit.new_string) for edit in self.edits]
        return build_multi_edit_content(snapshot, edits)
