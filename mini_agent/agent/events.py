from pathlib import Path

from mini_agent.permissions.schemas import (
    PermissionRequest,
    PermissionResult,
)
from mini_agent.changes.manager import FileChange

class AgentEvents:
    """Agent 提供的通知接口。调用方按需重写方法。"""

    def on_step_started(self, step: int) -> None:
        pass

    def on_text(self, text: str) -> None:
        pass

    def on_step_finished(self, finish_reason: str) -> None:
        pass

    def confirm_permission(
        self,
        request: PermissionRequest,
        result: PermissionResult,
    ) -> bool:
        """请求用户确认本次工具操作是否允许执行。"""

        # 默认情况下没有真实用户交互能力。
        # 例如离线调用 Agent Loop 或后台运行时，
        # 不能因为缺少确认界面就自动获得操作权限。
        return False

    def confirm_file_change(
        self,
        change: FileChange,
    ) -> bool:
        """展示文件修改差异，请求用户确认本次写入。"""

        # 非交互环境默认拒绝写入。
        return False

    def confirm_batch_read(
        self,
        *,
        pattern: str,
        targets: tuple[Path, ...],
    ) -> bool:
        """请求用户授权本次搜索读取指定的一组文件。"""

        # 没有交互能力时，默认拒绝批量读取。
        return False

    def on_tool_started(
        self,
        name: str,
        summary: str,
    ) -> None:
        """通知调用方工具即将执行，并提供参数摘要。"""

        pass

    def on_tool_finished(self, name: str, error: str | None) -> None:
        # error 为 None 表示成功。参数校验失败时，调用方可能只收到这一条失败通知。
        pass
