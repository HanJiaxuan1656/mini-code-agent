import os
from pathlib import Path

from mini_agent.tools.exceptions import (
    ToolExecutionError,
    ToolInputError,
    ToolPermissionError,
)


def resolve_workspace_path(
    path: str,
    *,
    workspace: Path,
) -> tuple[Path, Path]:
    """检查工作区边界，返回工作区根目录和实际目标路径。"""

    # 空字符串和纯空白字符串都不能作为有效的文件路径。
    # strip() 只用于判断，不修改原始文件名。
    if not path.strip():
        raise ToolInputError("文件路径不能为空。")

    # 空字节无法作为正常文件路径的一部分。
    # 提前拦截，避免底层文件系统操作抛出 ValueError。
    if "\x00" in path:
        raise ToolInputError("文件路径不能包含空字节。")

    relative_path = Path(path)

    # anchor 表示路径的锚点。
    # Windows 下可以识别绝对路径、盘符路径和根目录路径。
    # 模型只能提供相对于工作区的路径。
    if relative_path.anchor:
        raise ToolInputError("只允许使用相对路径。")

    try:
        # 工作区由用户指定，必须真实存在。
        # strict=True 表示路径不存在时立即抛出异常。
        root = workspace.resolve(strict=True)

        if not root.is_dir():
            raise ToolExecutionError("工作区不是目录。")

    except FileNotFoundError as exc:
        raise ToolExecutionError(
            "工作区不存在。"
        ) from exc

    except PermissionError as exc:
        raise ToolPermissionError(
            "没有权限访问工作区。"
        ) from exc

    except OSError as exc:
        raise ToolExecutionError(
            "工作区访问失败。"
        ) from exc

    try:
        # 将工作区和模型提供的相对路径拼接起来。
        #
        # resolve() 会解析 .. 和符号链接。
        # 例如工作区内的 public.txt 如果指向 .env，
        # 那么 target 将指向实际的 .env 文件。
        # 允许目标文件暂时不存在，为后续创建文件保留复用空间。
        # 除了路径不存在之外，其他解析异常仍然向外抛出，
        # 避免在路径没有被正确解析时继续进行权限判断。
        target = Path(
            os.path.realpath(
                root / relative_path,
                strict=os.path.ALLOW_MISSING,
            )
        )

    except NotADirectoryError as exc:
        raise ToolExecutionError("父路径不是目录，请检查路径中的文件名。") from exc

    except PermissionError as exc:
        raise ToolPermissionError(
            "没有权限访问目标路径。"
        ) from exc

    except OSError as exc:
        raise ToolExecutionError(
            "目标路径解析失败。"
        ) from exc

    # 路径虽然是相对路径，仍可能通过 .. 或符号链接越界。
    # 因此必须在解析完成之后检查实际目标。
    if not target.is_relative_to(root):
        raise ToolPermissionError(
            "禁止访问工作区以外的文件。"
        )

    # 同时返回已经解析过的工作区根目录和实际目标路径。
    # 调用方可以直接计算相对路径，无需再次访问文件系统。
    return root, target