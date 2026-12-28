import os
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from mini_agent.permissions.policy import evaluate_permission
from mini_agent.permissions.schemas import (
    Action,
    Decision,
    PermissionRequest,
)
from mini_agent.tools.context import ToolContext
from mini_agent.tools.exceptions import (
    ToolError,
    ToolExecutionError,
    ToolInputError,
    ToolPermissionError,
)


# 这些目录通常包含大量依赖或缓存，默认不主动深入搜索。
SKIP_DIRECTORIES = {
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".idea",
}


MAX_SCAN_ENTRIES = 5000
MAX_RESULTS = 100
MAX_OUTPUT_CHARS = 12_000


@dataclass(frozen=True)
class FileEntry:
    """一次目录遍历发现的文件或目录。"""

    # 相对于工作区的路径，供模型后续调用工具使用。
    path: Path

    # 相对于本次搜索起始目录的路径，用于 Glob 匹配。
    relative_path: Path

    is_dir: bool


@dataclass
class ScanStats:
    """记录遍历过程中的限制和跳过情况。"""

    visited: int = 0
    skipped: int = 0
    truncated: bool = False


def walk_entries(
    context: ToolContext,
    *,
    stats: ScanStats,
    max_depth: int | None = None,
) -> Iterator[FileEntry]:
    """按目录层级遍历工作区内允许查看的文件和目录。"""

    start = context.target

    if start is None:
        raise ToolPermissionError("缺少经过授权的目录路径。")

    if not start.is_dir():
        raise ToolInputError("目标不存在或不是目录。")

    try:
        root = context.workspace.resolve(strict=True)

    except OSError as exc:
        raise ToolExecutionError("工作区访问失败。") from exc

    if not start.is_relative_to(root):
        raise ToolPermissionError("禁止遍历工作区以外的目录。")

    # 使用队列进行广度优先遍历，优先返回较浅层的项目结构。
    queue = deque([(start, 0)])

    while queue:
        directory, depth = queue.popleft()

        try:
            # 目录入队后可能发生变化，进入之前再次确认实际目标。
            if directory.resolve(strict=True) != directory:
                stats.skipped += 1
                continue

            with os.scandir(directory) as entries:
                for entry in entries:

                    if stats.visited >= MAX_SCAN_ENTRIES:
                        stats.truncated = True
                        return

                    stats.visited += 1
                    target = Path(entry.path)

                    try:
                        # 跳过遍历过程中发现的链接，避免循环和跨目录跳转。
                        if entry.is_symlink() or target.is_junction():
                            stats.skipped += 1
                            continue

                        is_dir = entry.is_dir(follow_symlinks=False)

                        if is_dir and entry.name.lower() in SKIP_DIRECTORIES:
                            stats.skipped += 1
                            continue

                        if not is_dir and not entry.is_file(
                            follow_symlinks=False
                        ):
                            stats.skipped += 1
                            continue

                        path = target.relative_to(root)

                        result = evaluate_permission(
                            PermissionRequest(
                                action=Action.LIST,
                                path=str(path),
                            ),
                            workspace=root,
                        )

                        # 只返回允许浏览且实际目标没有变化的项目。
                        if (
                            result.decision != Decision.ALLOW
                            or result.target != target
                        ):
                            stats.skipped += 1
                            continue

                    except (OSError, ToolError):
                        stats.skipped += 1
                        continue

                    yield FileEntry(
                        path=path,
                        relative_path=target.relative_to(start),
                        is_dir=is_dir,
                    )

                    # 当前目录的直接子项属于下一层。
                    if is_dir and (
                        max_depth is None or depth + 1 < max_depth
                    ):
                        queue.append((target, depth + 1))

        except OSError as exc:
            # 起始目录无法访问时整个操作失败，子目录失败时继续搜索。
            if directory == start:
                raise ToolExecutionError("无法访问目标目录。") from exc

            stats.skipped += 1


def format_paths(
    lines: Iterator[str],
    *,
    stats: ScanStats,
) -> str:
    """收集路径结果，并限制返回给模型的文本规模。"""

    results: list[str] = []
    total_chars = 0

    for line in lines:
        if total_chars + len(line) + 1 > MAX_OUTPUT_CHARS:
            stats.truncated = True
            break

        results.append(line)
        total_chars += len(line) + 1

        # 收满结果后立即停止，避免继续向生成器请求下一项。
        if len(results) >= MAX_RESULTS or total_chars >= MAX_OUTPUT_CHARS:
            stats.truncated = True
            break

    if not results:
        results.append("在已浏览的范围内没有匹配项。")

    if stats.skipped:
        results.append(
            f"[提示] 已跳过 {stats.skipped} 个目录或文件。"
        )

    if stats.truncated:
        results.append(
            "[提示] 已达到扫描或输出限制，请缩小搜索范围。"
        )

    return "\n".join(results)