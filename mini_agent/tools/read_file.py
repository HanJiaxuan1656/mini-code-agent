from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from stat import S_ISREG
from typing import ClassVar

from pydantic import Field

from mini_agent.permissions.policy import evaluate_permission
from mini_agent.permissions.schemas import (
    Action,
    Decision,
    PermissionRequest,
)
from mini_agent.tools.base import Tool
from mini_agent.tools.context import ToolContext
from mini_agent.tools.exceptions import (
    ToolExecutionError,
    ToolInputError,
    ToolPermissionError,
)


# 单次最多读取 64 KiB，避免大文件占用过多内存和模型上下文。
MAX_FILE_BYTES = 64 * 1024

# 分段读取时限制单行大小和单次扫描量。
MAX_LINE_BYTES = 64 * 1024
MAX_SCAN_BYTES = 8 * 1024 * 1024

DEFAULT_READ_LINES = 100
MAX_READ_CHARS = 12_000


@contextmanager
def _translate_file_errors(subject: str) -> Iterator[None]:
    """将文件系统及文本解码异常转换为工具异常。"""

    try:
        # 执行 with 代码块中的文件操作。
        yield

    except FileNotFoundError as exc:
        raise ToolExecutionError(
            f"{subject}不存在。"
        ) from exc

    except PermissionError as exc:
        raise ToolPermissionError(
            f"没有权限访问{subject}。"
        ) from exc

    except NotADirectoryError as exc:
        raise ToolExecutionError(
            f"{subject}的路径中包含非目录组件。"
        ) from exc

    except UnicodeDecodeError as exc:
        raise ToolExecutionError(
            "文件不是有效的 UTF-8 文本。"
        ) from exc

    except OSError as exc:
        raise ToolExecutionError(
            f"{subject}访问失败：{type(exc).__name__}"
        ) from exc


def iter_checked_lines(
    target: Path,
    *,
    max_bytes: int = MAX_SCAN_BYTES,
) -> Iterator[tuple[int, str]]:
    """逐行读取已经获得内容读取权限的 UTF-8 文件。"""

    with _translate_file_errors("目标文件"):
        if not S_ISREG(target.stat().st_mode):
            raise ToolInputError("目标不是普通文件。")

        with target.open("rb") as file:
            number = 0

            while True:
                # 限制单行读取量，避免异常长行占用过多内存。
                data = file.readline(MAX_LINE_BYTES + 1)

                if not data:
                    break

                if len(data) > MAX_LINE_BYTES:
                    raise ToolExecutionError("文件中存在过长的行。")

                if file.tell() > max_bytes:
                    raise ToolExecutionError("超过单次文件扫描限制。")

                if b"\x00" in data:
                    raise ToolExecutionError("文件可能是二进制文件。")

                number += 1
                line = data.decode("utf-8").rstrip("\r\n")

                yield number, line


def _read_range(
    target: Path,
    *,
    offset: int,
    limit: int,
) -> str:
    """从指定行开始读取，并为每行添加真实行号。"""

    results: list[str] = []
    total_chars = 0

    for number, line in iter_checked_lines(target):
        if number < offset:
            continue

        text = f"{number} | {line}"

        if total_chars + len(text) + 1 > MAX_READ_CHARS:
            # 首行单独也放不下时，保留片段并推进到下一行，避免反复请求同一页。
            if not results:
                suffix = f"…[本行已截断，下一行是第 {number + 1} 行。]"
                return text[:MAX_READ_CHARS - len(suffix)] + suffix

            results.append(f"[提示] 达到输出限制，下一行是第 {number} 行。")
            break

        results.append(text)
        total_chars += len(text) + 1

        if len(results) >= limit:
            break

    if not results:
        return "文件为空或起始行超出文件范围。"

    return "\n".join(results)

def _read_checked_file(target: Path) -> str:
    """读取已经通过权限检查的目标文件。"""

    # 这个内部函数只负责实际文件读取。
    # 调用方需要保证 target 已经通过权限检查。
    with _translate_file_errors("目标文件"):

        # 获取文件元数据，文件不存在时由上下文管理器处理。
        file_stat = target.stat()

        # 只允许读取普通文件，避免将目录等特殊对象当成文本文件。
        if not S_ISREG(file_stat.st_mode):
            raise ToolInputError("目标不是普通文件。")

        # 多读取 1 字节，用于判断文件是否超过读取限制。
        # 即使文件非常大，也不会一次性全部载入内存。
        with target.open("rb") as file:
            data = file.read(MAX_FILE_BYTES + 1)

        if len(data) > MAX_FILE_BYTES:
            raise ToolExecutionError(
                "文件过大，超过单次读取限制。"
            )

        # 解码异常由 _translate_file_errors() 统一处理。
        return data.decode("utf-8")


def read_file(path: str, *, workspace: Path) -> str:
    """提供可以独立调用的文件读取入口。"""

    # 直接调用 read_file() 时没有经过 ToolExecutor，
    # 因此这个入口也必须执行权限检查。
    request = PermissionRequest(
        action=Action.READ,
        path=path,
    )

    result = evaluate_permission(
        request,
        workspace=workspace,
    )

    # 独立调用时没有 CLI 授权回调。
    # 明确禁止的操作直接拒绝，需要询问的操作也不能自动放行。
    if result.decision == Decision.DENY:
        raise ToolPermissionError(result.reason)

    if result.decision == Decision.ASK:
        raise ToolPermissionError(
            "读取该文件需要用户授权。"
        )

    # 防止权限模块返回不完整的允许结果。
    if result.decision != Decision.ALLOW or result.target is None:
        raise ToolPermissionError(
            "未获得有效的文件读取权限。"
        )

    return _read_checked_file(result.target)


class ReadFileTool(Tool):
    """读取工作区内的文本文件，支持按行分段读取。"""

    tool_name: ClassVar[str] = "read_file"

    description: ClassVar[str] = (
        "读取工作区内的 UTF-8 文本文件。"
        "小文件可以直接读取，大文件建议指定 offset 和 limit。"
        "分段读取时返回行号和对应内容。"
    )

    path: str = Field(
        min_length=1,
        description="相对于工作区根目录的文件路径。",
    )

    offset: int | None = Field(
        default=None,
        ge=1,
        description="起始行号，从 1 开始。",
    )

    limit: int | None = Field(
        default=None,
        ge=1,
        le=500,
        description="最多读取多少行，分段读取时默认 100 行。",
    )

    def summary(self) -> str:
        if self.offset is None and self.limit is None:
            return self.path

        return (
            f"{self.path}, "
            f"offset={self.offset or 1}, "
            f"limit={self.limit or DEFAULT_READ_LINES}"
        )

    def permission_request(self) -> PermissionRequest:
        return PermissionRequest(
            action=Action.READ,
            path=self.path,
        )

    def execute(self, *, context: ToolContext) -> str:
        target = context.target

        if target is None:
            raise ToolPermissionError("缺少经过授权的文件路径。")

        # 未指定分段参数时，保留原来的完整读取行为。
        if self.offset is None and self.limit is None:
            return _read_checked_file(target)

        return _read_range(
            target,
            offset=self.offset or 1,
            limit=self.limit or DEFAULT_READ_LINES,
        )
