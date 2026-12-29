from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG

from mini_agent.tools.exceptions import (
    ToolExecutionError,
    ToolPermissionError,
)


MAX_SNAPSHOT_BYTES = 1024 * 1024


@dataclass(frozen=True)
class FileSnapshot:
    """记录某个时刻的文件状态。"""

    path: Path
    existed: bool
    content: bytes


def capture_snapshot(
    path: Path,
    *,
    expected_exists: bool | None = None,
) -> FileSnapshot:
    """获取已经过权限检查的目标文件快照。"""

    try:
        # 文件不存在也是一种有效状态，后续可能需要创建它。
        try:
            file_stat = path.lstat()
        except FileNotFoundError:
            if expected_exists is True:
                raise ToolExecutionError(
                    "文件状态已发生变化，原文件已不存在，请重新操作。"
                ) from None
            return FileSnapshot(
                path=path,
                existed=False,
                content=b"",
            )

        # 新建流程没有获得读取授权，遇到后来出现的文件必须在打开前停止。
        if expected_exists is False:
            raise ToolExecutionError("文件状态已发生变化，同名文件已出现，请重新操作。")

        if not S_ISREG(file_stat.st_mode):
            raise ToolExecutionError(
                "只能为普通文件创建快照。"
            )

        if file_stat.st_size > MAX_SNAPSHOT_BYTES:
            raise ToolExecutionError(
                "文件超过 1 MiB，无法创建快照。"
            )

        # 限制实际读取量，防止检查大小后文件继续增长。
        with path.open("rb") as file:
            content = file.read(MAX_SNAPSHOT_BYTES + 1)

        if len(content) > MAX_SNAPSHOT_BYTES:
            raise ToolExecutionError(
                "文件超过 1 MiB，无法创建快照。"
            )

        return FileSnapshot(
            path=path,
            existed=True,
            content=content,
        )

    except PermissionError as exc:
        raise ToolPermissionError(
            "没有权限读取目标文件。"
        ) from exc

    except OSError as exc:
        raise ToolExecutionError(
            f"获取文件快照失败：{type(exc).__name__}"
        ) from exc


def check_unchanged(snapshot: FileSnapshot) -> None:
    """检查磁盘上的文件是否仍然与快照一致。"""

    current = capture_snapshot(snapshot.path, expected_exists=snapshot.existed)

    if current != snapshot:
        raise ToolExecutionError(
            "文件状态已发生变化，请重新读取文件后再操作。"
        )
