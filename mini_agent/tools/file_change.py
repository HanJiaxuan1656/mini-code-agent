from abc import abstractmethod

from pydantic import Field

from mini_agent.changes.snapshot import FileSnapshot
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
    ToolPermissionError,
)


class FileChangeTool(Tool):
    """文件修改工具的公共执行流程。"""

    path: str = Field(
        min_length=1,
        description="需要修改的文件路径，相对于当前工作区。",
    )

    def summary(self) -> str:
        return repr(self.path)

    def permission_request(self) -> PermissionRequest:
        return PermissionRequest(
            action=Action.WRITE,
            path=self.path,
        )

    @abstractmethod
    def build_content(self, snapshot: FileSnapshot) -> bytes:
        """由具体工具决定如何生成修改后的文件内容。"""

        ...

    def execute(self, *, context: ToolContext) -> str:
        """准备修改、请求 Diff 确认并应用修改。"""

        if context.target is None or context.write_target_existed is None:
            raise ToolPermissionError(
                "缺少已检查的文件目标。"
            )

        if context.changes is None:
            raise ToolExecutionError(
                "当前会话未提供文件修改管理器。"
            )

        request = self.permission_request()

        permission = evaluate_permission(
            request,
            workspace=context.workspace,
        )

        if (
            permission.decision != Decision.ASK
            or permission.target != context.target
        ):
            raise ToolPermissionError(
                "写入目标或权限已发生变化。"
            )

        change = context.changes.prepare(
            request_path=self.path,
            target=context.target,
            build_content=self.build_content,
            expected_exists=context.write_target_existed,
        )

        # 用户确认的是本次生成的具体差异。
        allowed = context.events.confirm_file_change(change)

        if allowed is not True:
            raise ToolPermissionError(
                "用户未授权本次文件修改。"
            )

        # 用户确认期间，目标路径或权限可能发生变化。
        checked = evaluate_permission(
            request,
            workspace=context.workspace,
        )

        if checked != permission:
            raise ToolPermissionError(
                "授权期间写入目标或权限发生变化。"
            )

        context.changes.apply(change)

        # 只记录已落盘的修改，拒绝或写入失败时版本不变。
        if context.state is not None:
            context.state.verification.record_change()

        operation = "修改" if change.before.existed else "创建"

        result = f"已成功{operation}文件：{self.path}"
        if not change.after.content:
            result += "\n文件仍然存在。清空不是删除；若目标是删除，请报告阻塞。"
        return result
