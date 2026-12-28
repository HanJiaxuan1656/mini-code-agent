from typing import ClassVar

from pydantic import Field

from mini_agent.permissions.schemas import Action, PermissionRequest
from mini_agent.tools.base import Tool
from mini_agent.tools.context import ToolContext
from mini_agent.tools.traversal import (
    ScanStats,
    format_paths,
    walk_entries,
)


class ListDirectoryTool(Tool):
    """查看工作区内的目录结构。"""

    tool_name: ClassVar[str] = "list_directory"

    description: ClassVar[str] = (
        "列出指定目录下的文件和子目录，适合探索项目结构。"
        "默认只查看一层，可通过 max_depth 增加遍历深度。"
        "返回相对于工作区的路径。"
    )

    path: str = Field(
        default=".",
        min_length=1,
        description="相对于工作区的起始目录，默认为工作区根目录。",
    )

    max_depth: int = Field(
        default=1,
        ge=1,
        le=5,
        description="最大遍历深度，取值为 1 到 5。",
    )

    def summary(self) -> str:
        return f"{self.path}, depth={self.max_depth}"

    def permission_request(self) -> PermissionRequest:
        return PermissionRequest(
            action=Action.LIST,
            path=self.path,
        )

    def execute(self, *, context: ToolContext) -> str:
        stats = ScanStats()

        entries = walk_entries(
            context,
            stats=stats,
            max_depth=self.max_depth,
        )

        # 生成器表达式按需格式化，避免提前收集所有路径。
        lines = (
            f"[DIR]  {entry.path.as_posix()}/"
            if entry.is_dir
            else f"[FILE] {entry.path.as_posix()}"
            for entry in entries
        )

        return format_paths(lines, stats=stats)