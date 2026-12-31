from pathlib import Path

from mini_agent.agent.completion import CompletionCheck
from mini_agent.agent.todo import TodoItem
from mini_agent.changes.manager import FileChange
from mini_agent.execution.schemas import ExecutionPlan, ExecutionResult
from mini_agent.permissions.schemas import (
    PermissionRequest,
    PermissionResult,
    ReadScope,
)


class AgentEvents:
    """Agent 提供的通知接口。调用方按需重写方法。"""

    def on_step_started(self, step: int, max_steps: int) -> None:
        pass

    def on_text(self, text: str) -> None:
        pass

    def on_model_finished(self) -> None:
        """模型输出结束，此时本步工具可能还没有执行。"""

    def on_step_finished(self, finish_reason: str) -> None:
        """本步结束，包括工具、清单检查以及异常收尾。"""

    def on_todo_progress(
        self, items: tuple[TodoItem, ...], check: CompletionCheck,
    ) -> None:
        """收到一批工具调用后的任务快照。"""

    def on_completion_reminder(self) -> None:
        """发现遗漏且还有执行预算，准备提醒模型。"""

    def confirm_execution(self, plan: ExecutionPlan) -> bool:
        """只批准展示的这一次执行，无交互时默认拒绝。"""
        return False

    def on_execution_finished(self, result: ExecutionResult) -> None:
        pass

    def confirm_permission(
        self,
        request: PermissionRequest,
        result: PermissionResult,
    ) -> ReadScope | None:
        """选择读取授权范围。无法交互时默认拒绝。"""
        return None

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
    ) -> ReadScope | None:
        """选择本次搜索所列文件的读取授权范围。"""
        return None

    def on_tool_started(
        self,
        name: str,
        summary: str,
    ) -> None:
        """通知调用方工具即将执行，并提供参数摘要。"""

        pass

    def on_tool_duration(self, seconds: float) -> None:
        """记录一次调用的总耗时，包括校验、审批和执行。"""

    def on_tool_finished(self, name: str, error: str | None) -> None:
        # error 为 None 表示成功。参数校验失败时，调用方可能只收到这一条失败通知。
        pass
