import logging
from collections.abc import Callable
from dataclasses import dataclass

from mini_agent.permissions.schemas import Action
from mini_agent.tools.exceptions import ToolPermissionError


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolOutcome:
    """一次工具调用的结果摘要。"""

    call_id: str
    name: str

    # 参数错误或提前拒绝时，工具可能尚未开始执行。
    started: bool

    # None 表示工具正常返回。
    error_type: str | None


@dataclass(frozen=True)
class ToolHooks:
    """当前任务使用的工具执行钩子。"""

    before: Callable[[Action], bool] | None = None
    after: Callable[[ToolOutcome], None] | None = None

    def check(self, action: Action) -> None:
        """执行前置检查，决定是否允许继续权限检查。"""

        if self.before is None:
            return

        try:
            allowed = self.before(action)

        except Exception as exc:
            # 前置检查异常时，不能默认放行。
            raise ToolPermissionError(
                "工具前置检查异常，本次调用已阻止。"
            ) from exc

        if allowed is not True:
            raise ToolPermissionError(
                "当前任务不允许执行此类操作。"
            )

    def notify(self, outcome: ToolOutcome) -> None:
        """通知后置 Hook 本次工具调用的结果。"""

        if self.after is None:
            return

        try:
            self.after(outcome)

        except Exception:
            # 工具可能已经产生实际修改，观察逻辑异常不能改变执行结果。
            logger.warning(
                "工具后置 Hook 执行失败，已保留原始工具结果。"
            )


def read_only(action: Action) -> bool:
    """允许浏览和读取工作区，并管理当前任务清单。"""

    return action in (
        Action.LIST,
        Action.READ,
        Action.TODO,
    )