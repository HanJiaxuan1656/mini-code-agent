from pathlib import Path

from mini_agent.permissions.schemas import (
    Action,
    Decision,
    PermissionRequest,
    PermissionResult,
    ReadScope,
)


ReadKey = tuple[Path, Path, Path]


class PermissionManager:
    """保存本地会话中的文件读取授权，不缓存文件正文。"""

    def __init__(self) -> None:
        self._task_reads: set[ReadKey] = set()
        self._session_reads: set[ReadKey] = set()

    def begin_task(self) -> None:
        self._task_reads.clear()

    @staticmethod
    def _read_key(
        request: PermissionRequest,
        result: PermissionResult,
        workspace: Path,
    ) -> ReadKey | None:
        # 仅复用本次策略仍要求询问的读取，不能绕过 DENY 或批准写入。
        if (
            request.action != Action.READ
            or result.decision != Decision.ASK
            or request.path is None
            or result.target is None
        ):
            return None

        # 限定工作区、请求路径和解析后的目标，防止别名改指后沿用旧授权。
        return workspace, Path(request.path), result.target

    def is_approved(
        self,
        request: PermissionRequest,
        result: PermissionResult,
        *,
        workspace: Path,
    ) -> bool:
        key = self._read_key(request, result, workspace)
        return key is not None and (
            key in self._task_reads or key in self._session_reads
        )

    def remember(
        self,
        request: PermissionRequest,
        result: PermissionResult,
        scope: ReadScope,
        *,
        workspace: Path,
    ) -> None:
        """只在用户同意且重新检查目标通过后调用。"""
        key = self._read_key(request, result, workspace)
        if key is None:
            return

        if scope is ReadScope.TASK:
            self._task_reads.add(key)
        elif scope is ReadScope.SESSION:
            self._session_reads.add(key)
