from pathlib import Path
from typing import ClassVar

from pydantic import Field

from mini_agent.permissions.schemas import Action, PermissionRequest
from mini_agent.tools.base import Tool
from mini_agent.tools.context import ToolContext
from mini_agent.tools.exceptions import ToolInputError
from mini_agent.tools.traversal import (
    ScanStats,
    format_paths,
    walk_entries,
)


class GlobTool(Tool):
    """根据 Glob 路径模式查找文件。"""

    tool_name: ClassVar[str] = "glob"

    description: ClassVar[str] = (
        "根据文件名或路径通配符递归查找普通文件。"
        "例如 **/*.py 查找所有 Python 文件，"
        "**/test_*.py 查找测试文件。"
        "只返回路径，不读取文件内容。"
    )

    pattern: str = Field(
        min_length=1,
        max_length=256,
        description="相对于起始目录的 Glob 匹配模式。",
    )

    path: str = Field(
        default=".",
        min_length=1,
        description="相对于工作区的搜索起始目录。",
    )

    def summary(self) -> str:
        return f"{self.pattern}, path={self.path}"

    def permission_request(self) -> PermissionRequest:
        return PermissionRequest(
            action=Action.LIST,
            path=self.path,
        )

    def execute(self, *, context: ToolContext) -> str:
        pattern = Path(self.pattern)

        if not self.pattern.strip() or "\x00" in self.pattern:
            raise ToolInputError("搜索模式不能为空或包含空字节。")

        if pattern.anchor or ".." in pattern.parts:
            raise ToolInputError(
                "搜索模式必须是相对模式，不能包含上级目录。"
            )

        stats = ScanStats()

        entries = walk_entries(
            context,
            stats=stats,
        )

        # 相对于搜索起点匹配，返回相对于工作区的路径。
        lines = (
            entry.path.as_posix()
            for entry in entries
            if not entry.is_dir
            and entry.relative_path.full_match(pattern)
        )

        return format_paths(lines, stats=stats)