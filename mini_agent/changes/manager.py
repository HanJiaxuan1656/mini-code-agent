import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISDIR

from mini_agent.changes.diff import generate_diff
from mini_agent.changes.snapshot import (
    MAX_SNAPSHOT_BYTES,
    FileSnapshot,
    capture_snapshot,
    check_unchanged,
)
from mini_agent.permissions.workspace import resolve_workspace_path
from mini_agent.tools.exceptions import (
    ToolExecutionError,
    ToolPermissionError,
)


@dataclass(frozen=True)
class FileChange:
    """记录一次文件修改前后的状态及预览内容。"""

    request_path: str
    before: FileSnapshot
    after: FileSnapshot
    diff: str
    missing_dirs: tuple[Path, ...]
    parent_stat: os.stat_result


def _parent_plan(target: Path) -> tuple[tuple[Path, ...], os.stat_result]:
    """从目标向上找最近的已有目录，只预览，不创建。"""
    missing = []
    for parent in target.parents:
        try:
            info = parent.lstat()
        except FileNotFoundError:
            missing.append(parent)
            continue
        except OSError as exc:
            raise ToolExecutionError("无法检查父目录，请核对路径及访问权限。") from exc
        if not S_ISDIR(info.st_mode):
            raise ToolExecutionError("父路径不是目录，请选择其他路径。")
        return tuple(reversed(missing)), info
    raise ToolExecutionError("无法定位已有父目录。")


def _cleanup_dirs(created: list[tuple[Path, os.stat_result]]) -> None:
    # 只从最深处逐级回收本次创建的空目录。遇到替换、重定向或新增内容即停止。
    for path, info in reversed(created):
        try:
            if path.resolve(strict=True) != path or not os.path.samestat(info, path.lstat()):
                break
            path.rmdir()
        except OSError:
            break


class ChangeManager:
    """管理文件修改，并保留最近一次成功修改的撤销记录。"""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve(strict=True)
        self._last_change: FileChange | None = None
        self._created_dirs: list[tuple[Path, os.stat_result]] = []

    def prepare(
        self,
        *,
        request_path: str,
        target: Path,
        build_content: Callable[[FileSnapshot], bytes],
        expected_exists: bool | None = None,
    ) -> FileChange:
        """根据已授权的目标文件准备修改，不写入磁盘。"""

        self._check_target(request_path, target)

        missing, parent_stat = _parent_plan(target)
        before = capture_snapshot(target, expected_exists=expected_exists)
        new_content = build_content(before)

        if len(new_content) > MAX_SNAPSHOT_BYTES:
            raise ToolExecutionError(
                "修改后的文件不能超过 1 MiB。"
            )

        after = FileSnapshot(
            path=target,
            existed=True,
            content=new_content,
        )

        if before == after:
            raise ToolExecutionError(
                "文件内容没有变化，无需修改。"
            )

        diff = generate_diff(
            before,
            new_content,
            workspace=self.workspace,
        )

        return FileChange(
            request_path=request_path,
            before=before,
            after=after,
            diff=diff,
            missing_dirs=missing,
            parent_stat=parent_stat,
        )

    def apply(self, change: FileChange) -> None:
        """用户确认后，应用已经预览的修改。"""

        self._check_target(change.request_path, change.before.path)
        missing, current = _parent_plan(change.before.path)
        if missing != change.missing_dirs or not os.path.samestat(current, change.parent_stat):
            raise ToolExecutionError("审批期间父目录状态已变化，请重新确认。")

        created: list[tuple[Path, os.stat_result]] = []
        try:
            self._transition(change, undo=False, created=created)
        except BaseException:
            _cleanup_dirs(created)
            raise

        # 写入失败不能覆盖前一次成功操作的撤销记录。
        self._last_change = change
        self._created_dirs = created

    def undo(self) -> None:
        """撤销最近一次成功执行的修改。"""

        change = self._last_change

        if change is None:
            raise ToolExecutionError(
                "当前没有可以撤销的修改。"
            )

        self._transition(change, undo=True, created=self._created_dirs)
        self._last_change = None
        _cleanup_dirs(self._created_dirs)
        self._created_dirs = []

    def _check_target(
        self,
        request_path: str,
        target: Path,
    ) -> None:
        """重新解析原始请求路径，检查实际目标是否发生变化。"""

        root, current = resolve_workspace_path(
            request_path,
            workspace=self.workspace,
        )

        if root != self.workspace or current != target:
            raise ToolPermissionError(
                "目标路径已发生变化，请重新确认。"
            )

    def _transition(
        self,
        change: FileChange,
        *,
        undo: bool,
        created: list[tuple[Path, os.stat_result]],
    ) -> None:
        expected, desired = change.before, change.after
        if undo:
            expected, desired = desired, expected
        target = expected.path
        if target != desired.path:
            raise ToolExecutionError("修改前后的目标路径不一致。")

        try:
            if not undo:
                for directory in change.missing_dirs:
                    self._check_target(change.request_path, target)
                    parent = created[-1][1] if created else change.parent_stat
                    if not os.path.samestat(parent, directory.parent.lstat()):
                        raise ToolExecutionError("创建期间父目录已被替换，请重新确认。")
                    directory.mkdir()
                    created.append((directory, directory.lstat()))

            self._check_target(change.request_path, target)
            parent = created[-1][1] if created else change.parent_stat
            if not os.path.samestat(parent, target.parent.lstat()):
                raise ToolExecutionError("目标父目录已被替换，请重新确认。")
            check_unchanged(expected)
            if not desired.existed:
                target.unlink()
            else:
                self._write_file(
                    request_path=change.request_path,
                    expected=expected,
                    content=desired.content,
                    parent=parent,
                )

        except FileExistsError as exc:
            raise ToolExecutionError("同名文件或目录已出现，请重新检查路径。") from exc
        except NotADirectoryError as exc:
            raise ToolExecutionError("父路径不是目录，请更换文件路径。") from exc
        except FileNotFoundError as exc:
            raise ToolExecutionError("目标或父目录已消失，请重新检查路径。") from exc
        except PermissionError as exc:
            raise ToolPermissionError(
                "没有权限修改目标文件。"
            ) from exc

        except OSError as exc:
            raise ToolExecutionError(
                f"文件修改失败：{type(exc).__name__}"
            ) from exc

    def _write_file(
        self,
        *,
        request_path: str,
        expected: FileSnapshot,
        content: bytes,
        parent: os.stat_result,
    ) -> None:
        """完整写入临时文件后再发布，新建时禁止覆盖同名文件。"""

        target = expected.path
        temp_path: Path | None = None
        temp_stat: os.stat_result | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=".mini-agent-",
                suffix=".tmp",
                delete=False,
            ) as file:
                temp_path = Path(file.name)
                temp_stat = temp_path.lstat()
                file.write(content)

            # 写临时文件期间，用户仍有可能替换目录或目标文件。
            self._check_target(request_path, target)
            if not os.path.samestat(parent, target.parent.lstat()):
                raise ToolExecutionError("写入期间父目录已变化，请重新确认。")
            if expected.existed:
                shutil.copymode(target, temp_path)
            check_unchanged(expected)
            if not os.path.samestat(temp_stat, temp_path.lstat()):
                raise ToolExecutionError("临时文件已被替换，已停止写入。")

            if expected.existed:
                os.replace(temp_path, target)
                temp_path = None
            elif os.name == "nt":
                # Windows rename 在目标已存在时失败，POSIX rename 会覆盖目标。
                os.rename(temp_path, target)
                temp_path = None
            else:
                os.link(temp_path, target)

        finally:
            if temp_path is not None and temp_stat is not None:
                try:
                    if (temp_path.resolve(strict=True) == temp_path
                            and os.path.samestat(temp_stat, temp_path.lstat())):
                        temp_path.unlink()
                except OSError:
                    # 清理失败不能让已发布的文件丢失撤销记录。
                    pass
