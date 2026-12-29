from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from mini_agent.permissions.policy import evaluate_permission
from mini_agent.permissions.schemas import (
    Action,
    Decision,
    PermissionRequest,
    PermissionResult,
    ReadScope,
)
from mini_agent.tools.base import Tool
from mini_agent.tools.context import ToolContext
from mini_agent.tools.exceptions import (
    ToolError,
    ToolInputError,
    ToolPermissionError,
)
from mini_agent.tools.read_file import iter_checked_lines
from mini_agent.tools.traversal import (
    ScanStats,
    format_paths,
    walk_entries,
)


MAX_BATCH_FILES = 10
MAX_SEARCH_FILES = 200
MAX_SEARCH_BYTES = 1024 * 1024
MAX_MATCH_CHARS = 300


@dataclass(frozen=True)
class PendingRead:
    """保存待授权文件的请求和首次权限检查结果。"""

    path: Path
    request: PermissionRequest
    result: PermissionResult


@dataclass
class GrepStats(ScanStats):
    """在目录遍历统计的基础上记录内容搜索情况。"""

    searched: int = 0
    unapproved: int = 0
    batch_too_large: bool = False


class GrepTool(Tool):
    """在工作区内搜索包含指定字符串的文本行。"""

    tool_name: ClassVar[str] = "grep"

    description: ClassVar[str] = (
        "递归搜索文本文件中包含指定字符串的行。"
        "返回文件路径、行号和匹配内容。"
        "支持忽略大小写，当前不支持正则表达式。"
    )

    pattern: str = Field(
        min_length=1,
        max_length=256,
        description="要查找的普通字符串。",
    )

    path: str = Field(
        default=".",
        min_length=1,
        description="相对于工作区的搜索起始目录。",
    )

    ignore_case: bool = Field(
        default=False,
        description="是否忽略大小写。",
    )

    def summary(self) -> str:
        return f"{self.pattern!r}, path={self.path}"

    def permission_request(self) -> PermissionRequest:
        # 初始授权只申请目录浏览，文件内容在遍历时逐个检查。
        return PermissionRequest(
            action=Action.LIST,
            path=self.path,
        )

    def _search_file(
        self,
        *,
        path: Path,
        target: Path,
        stats: GrepStats,
    ) -> Iterator[str]:
        """在一个已经获准读取的文件中查找匹配行。"""

        keyword = (
            self.pattern.casefold()
            if self.ignore_case
            else self.pattern
        )

        stats.searched += 1

        try:
            for number, line in iter_checked_lines(
                target,
                max_bytes=MAX_SEARCH_BYTES,
            ):
                candidate = (
                    line.casefold()
                    if self.ignore_case
                    else line
                )

                pos = candidate.find(keyword)
                if pos < 0:
                    continue

                # casefold 可能把一个字符展开为多个字符，截取前先定位到原文。
                if self.ignore_case and len(candidate) != len(line):
                    end = 0
                    for index, char in enumerate(line):
                        end += len(char.casefold())
                        if end > pos:
                            pos = index
                            break

                # 尽量保留命中前的 30 个字符，靠近行尾时向前补足上下文。
                start = max(0, min(pos - 30, len(line) - MAX_MATCH_CHARS))
                stop = start + MAX_MATCH_CHARS
                text = line[start:stop]
                if start:
                    text = "…" + text
                if stop < len(line):
                    text += "…"

                yield f"{path.as_posix()}:{number}: {text}"

        except ToolError:
            # 文件过大、编码异常或访问失败时继续搜索其他文件。
            stats.skipped += 1

    def _search(
        self,
        context: ToolContext,
        stats: GrepStats,
    ) -> Iterator[str]:
        """边遍历边搜索，最后统一处理需要授权的文件。"""

        start = context.target

        if start is None:
            raise ToolPermissionError("缺少经过授权的搜索目录。")

        pending: list[PendingRead] = []

        for entry in walk_entries(context, stats=stats):
            if entry.is_dir:
                continue

            if stats.searched >= MAX_SEARCH_FILES:
                stats.truncated = True
                return

            request = PermissionRequest(
                action=Action.READ,
                path=str(entry.path),
            )

            try:
                result = evaluate_permission(
                    request,
                    workspace=context.workspace,
                )

            except ToolError:
                stats.skipped += 1
                continue

            # 确认当前读取目标仍是遍历时发现的那个路径。
            expected = start / entry.relative_path

            if result.decision == Decision.DENY or result.target != expected:
                stats.skipped += 1
                continue

            cached = (
                context.permissions is not None
                and context.permissions.is_approved(
                    request, result, workspace=context.workspace,
                )
            )
            if result.decision == Decision.ASK and not cached:
                pending.append(
                    PendingRead(
                        path=entry.path,
                        request=request,
                        result=result,
                    )
                )
                continue

            if result.decision == Decision.ALLOW or cached:
                yield from self._search_file(
                    path=entry.path,
                    target=expected,
                    stats=stats,
                )

        if not pending:
            return

        if stats.searched >= MAX_SEARCH_FILES:
            stats.truncated = True
            stats.unapproved = len(pending)
            return

        # 待授权文件太多时，提示模型缩小范围。
        if len(pending) > MAX_BATCH_FILES:
            stats.batch_too_large = True
            stats.unapproved = len(pending)
            return

        # 只申请剩余搜索额度内能够处理的文件。
        remaining = MAX_SEARCH_FILES - stats.searched

        if len(pending) > remaining:
            stats.unapproved += len(pending) - remaining
            stats.truncated = True
            pending = pending[:remaining]

        targets = tuple(
            item.result.target
            for item in pending
            if item.result.target is not None
        )

        scope = context.events.confirm_batch_read(
            pattern=self.pattern,
            targets=targets,
        )

        if not isinstance(scope, ReadScope):
            stats.unapproved += len(pending)
            return

        for item in pending:
            try:
                checked = evaluate_permission(
                    item.request,
                    workspace=context.workspace,
                )

            except ToolError:
                stats.skipped += 1
                continue

            # 授权只对用户确认时展示的目标生效。
            if checked != item.result or checked.target is None:
                stats.skipped += 1
                continue

            if context.permissions is not None:
                context.permissions.remember(
                    item.request, checked, scope, workspace=context.workspace,
                )

            yield from self._search_file(
                path=item.path,
                target=checked.target,
                stats=stats,
            )

    def execute(self, *, context: ToolContext) -> str:
        if not self.pattern.strip():
            raise ToolInputError("搜索关键词不能为空。")

        stats = GrepStats()

        lines = self._search(context, stats)

        # format_paths 消费生成器，搜索在此过程中实际进行。
        content = format_paths(lines, stats=stats)

        summary = [
            content,
            f"[统计] 已尝试搜索 {stats.searched} 个文件。",
        ]

        if stats.unapproved:
            summary.append(
                f"[提示] 有 {stats.unapproved} 个文件未获授权，未搜索其内容。"
            )

        if stats.batch_too_large:
            summary.append(
                "[提示] 待授权文件过多，请缩小搜索范围。"
            )

        return "\n".join(summary)
