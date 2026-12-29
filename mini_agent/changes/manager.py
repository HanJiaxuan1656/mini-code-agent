import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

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


class ChangeManager:
    """管理文件修改，并保留最近一次成功修改的撤销记录。"""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve(strict=True)
        self._last_change: FileChange | None = None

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
        )

    def apply(self, change: FileChange) -> None:
        """用户确认后，应用已经预览的修改。"""

        self._transition(
            request_path=change.request_path,
            expected=change.before,
            desired=change.after,
        )

        # 只有成功写入后，才覆盖上一条撤销记录。
        self._last_change = change

    def undo(self) -> None:
        """撤销最近一次成功执行的修改。"""

        change = self._last_change

        if change is None:
            raise ToolExecutionError(
                "当前没有可以撤销的修改。"
            )

        self._transition(
            request_path=change.request_path,
            expected=change.after,
            desired=change.before,
        )

        # 撤销成功后清空记录，防止重复撤销。
        self._last_change = None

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
        *,
        request_path: str,
        expected: FileSnapshot,
        desired: FileSnapshot,
    ) -> None:
        """确认当前状态符合预期后，将文件切换到目标状态。"""

        if expected.path != desired.path:
            raise ToolExecutionError(
                "修改前后的目标路径不一致。"
            )

        target = expected.path

        try:
            self._check_target(request_path, target)
            check_unchanged(expected)

            if not desired.existed:
                # 撤销新建文件时，需要删除文件。
                target.unlink()

            elif not expected.existed:
                # 独占创建，避免意外覆盖刚出现的同名文件。
                with target.open("xb") as file:
                    file.write(desired.content)

            else:
                self._replace_file(
                    request_path=request_path,
                    expected=expected,
                    content=desired.content,
                )

        except PermissionError as exc:
            raise ToolPermissionError(
                "没有权限修改目标文件。"
            ) from exc

        except OSError as exc:
            raise ToolExecutionError(
                f"文件修改失败：{type(exc).__name__}"
            ) from exc

    def _replace_file(
        self,
        *,
        request_path: str,
        expected: FileSnapshot,
        content: bytes,
    ) -> None:
        """先写入临时文件，再替换已有文件。"""

        target = expected.path
        temp_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=".mini-agent-",
                suffix=".tmp",
                delete=False,
            ) as file:
                temp_path = Path(file.name)
                file.write(content)

            # 尽量保留原文件的权限位，例如脚本的可执行权限。
            shutil.copymode(target, temp_path)

            # 写临时文件期间，用户仍有可能修改目标文件。
            self._check_target(request_path, target)
            check_unchanged(expected)

            os.replace(temp_path, target)

        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
