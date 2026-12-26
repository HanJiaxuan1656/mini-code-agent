from typing import ClassVar

from pydantic import Field

from mini_agent.tools.base import Tool
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from stat import S_ISDIR, S_ISREG

from mini_agent.tools.exceptions import (
    ToolExecutionError,
    ToolInputError,
    ToolPermissionError,
)

# 单次最多读取 64 KiB，避免大文件占用过多内存和模型上下文
MAX_FILE_BYTES = 64 * 1024


@contextmanager
def _translate_file_errors(subject: str) -> Iterator[None]:
    """将文件系统及文本解码异常转换为工具异常。"""

    try:
        # 执行 with 代码块中的文件操作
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
        # 处理其他未单独分类的文件系统异常
        raise ToolExecutionError(
            f"{subject}访问失败：{type(exc).__name__}"
        ) from exc


# 模型给出相对路径 path，执行器提供用户选定的 workspace。
# 即使调用方绕过 ReadFileTool 直接调用本函数，也要检查实际读取范围。
def read_file(path: str, *, workspace: Path) -> str:
    """读取指定工作区内的 UTF-8 文本文件。"""

    # min_length=1 仍允许纯空白字符串。这里只用 strip() 判断是否为空，
    # 后续仍用原始 path，保留文件名中有意义的空格。
    if not path.strip():
        raise ToolInputError("文件路径不能为空。")
    # 文件路径不能包含空字节，否则底层文件操作可能抛出 ValueError
    if "\x00" in path:
        raise ToolInputError("文件路径不能包含空字节。")

    relative_path = Path(path)

    # 只允许相对路径，拒绝绝对路径及带盘符的路径
    if relative_path.anchor:
        raise ToolInputError("只允许使用相对路径。")

    # 工作区由程序提供，必须真实存在且为目录
    with _translate_file_errors("工作区"):
        root = workspace.resolve(strict=True)

        if not S_ISDIR(root.stat().st_mode):
            raise ToolExecutionError("工作区不是目录。")

    # 将文件系统异常统一转换为工具异常
    with _translate_file_errors("目标文件"):

        # 相对路径也可能通过 .. 或符号链接指向工作区外，先解析再判断归属。
        target = (root / relative_path).resolve()

        # 检查解析后的实际路径是否仍位于工作区内
        if not target.is_relative_to(root):
            raise ToolPermissionError(
                "禁止读取工作区以外的文件。"
            )

        # 获取文件元数据，文件不存在时由上下文管理器处理
        file_stat = target.stat()

        # 只允许读取普通文件
        if not S_ISREG(file_stat.st_mode):
            raise ToolInputError(f"目标不是普通文件：{path}")

        # 多读 1 字节就能区分“恰好达到上限”和“超过上限”，无需载入整个大文件。
        with target.open("rb") as file:
            data = file.read(MAX_FILE_BYTES + 1)

        if len(data) > MAX_FILE_BYTES:
            raise ToolExecutionError("文件过大，超过单次读取限制。")

        # 解码失败时由上下文管理器转换异常
        return data.decode("utf-8")


class ReadFileTool(Tool):
    """读取工作区内文本文件的工具。"""

    # 工具名称和描述由程序定义
    tool_name: ClassVar[str] = "read_file"

    description: ClassVar[str] = (
        "读取工作区内的 UTF-8 文本文件。"
        "path 必须是相对于工作区根目录的相对路径。"
    )

    # path 是模型唯一需要提供的字段。没有默认值，所以它是必填项。
    # Pydantic 负责检查类型和最小长度，read_file() 结合实际工作区检查路径。
    path: str = Field(
        min_length=1,
        description="相对于工作区根目录的文件路径。",
    )

    def summary(self) -> str:
        """终端展示时只显示文件路径。"""

        return self.path

    def execute(self, *, workspace: Path) -> str:
        """调用已有的文件读取函数。"""

        return read_file(
            self.path,
            workspace=workspace,
        )
