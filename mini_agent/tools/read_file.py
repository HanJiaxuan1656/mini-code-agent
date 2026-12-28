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
from mini_agent.tools.exceptions import (
    ToolExecutionError,
    ToolInputError,
    ToolPermissionError,
)


# 单次最多读取 64 KiB，避免大文件占用过多内存和模型上下文。
MAX_FILE_BYTES = 64 * 1024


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
    """读取工作区内文本文件的工具。"""

    tool_name: ClassVar[str] = "read_file"

    description: ClassVar[str] = (
        "读取工作区内的 UTF-8 文本文件。"
        "path 必须是相对于工作区根目录的相对路径。"
        "部分文件需要用户授权，敏感文件禁止读取。"
    )

    # 模型仍然只需要提供 path。
    # workspace 和经过权限检查的 target 都由程序控制。
    path: str = Field(
        min_length=1,
        description="相对于工作区根目录的文件路径。",
    )

    def summary(self) -> str:
        """返回适合在终端展示的文件路径。"""

        return self.path

    def permission_request(self) -> PermissionRequest:
        """声明本次工具调用希望读取哪个文件。"""

        # self.path 来自经过 Pydantic 校验的模型参数。
        # 这里只负责描述操作，不决定是否允许读取。
        return PermissionRequest(
            action=Action.READ,
            path=self.path,
        )

    def execute(self, *, target: Path | None) -> str:
        """使用执行器传入的已授权目标路径读取文件。"""

        # 文件读取工具必须存在具体目标。
        # 如果执行器没有提供目标，不能退回使用 self.path。
        if target is None:
            raise ToolPermissionError(
                "缺少经过授权的文件路径。"
            )

        return _read_checked_file(target)