from dataclasses import dataclass, replace
from enum import StrEnum


class TodoStatus(StrEnum):
    """任务当前所处的状态。"""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"


class VerificationRequirement(StrEnum):
    """任务创建时声明，后续状态更新不能降低验证要求。"""

    NONE = "none"
    TESTS = "tests"
    CHANGE_AND_TESTS = "change_and_tests"


class TodoError(ValueError):
    """任务创建或状态更新不符合规则。"""


@dataclass(frozen=True)
class TodoDraft:
    """创建任务时需要提供的信息。"""

    content: str
    completion_criteria: str
    verification: VerificationRequirement = VerificationRequirement.NONE


@dataclass(frozen=True)
class TodoUpdate:
    """对已有任务提交的一次状态更新。"""

    id: int
    status: TodoStatus
    blocked_reason: str | None = None


@dataclass(frozen=True)
class TodoItem:
    """任务管理器内部保存的完整任务。"""

    id: int
    content: str
    completion_criteria: str
    status: TodoStatus = TodoStatus.PENDING
    blocked_reason: str | None = None
    verification: VerificationRequirement = VerificationRequirement.NONE


# 限制每种状态允许转换到的目标状态。
ALLOWED_TRANSITIONS = {
    TodoStatus.PENDING: {
        TodoStatus.IN_PROGRESS,
        # 规划时已知缺少能力或授权，无需先假装开始执行。
        TodoStatus.BLOCKED,
    },
    TodoStatus.IN_PROGRESS: {
        TodoStatus.COMPLETED,
        TodoStatus.BLOCKED,
    },
    TodoStatus.BLOCKED: {
        TodoStatus.IN_PROGRESS,
    },
    TodoStatus.COMPLETED: {
        TodoStatus.IN_PROGRESS,
        # 最终核对发现尚有无法处理的部分，允许直接纠正之前的勾选。
        TodoStatus.BLOCKED,
    },
}


class TodoManager:
    """管理单轮用户任务中的 Todo 清单。"""

    def __init__(self) -> None:
        self._items: dict[int, TodoItem] = {}
        self._next_id = 1

    def create(
        self,
        drafts: list[TodoDraft],
    ) -> tuple[TodoItem, ...]:
        """批量创建任务，由管理器统一分配 ID。"""

        if not drafts:
            raise TodoError("至少需要创建一个任务。")

        created: list[TodoItem] = []

        for draft in drafts:
            content = draft.content.strip()
            criteria = draft.completion_criteria.strip()

            if not content:
                raise TodoError("任务描述不能为空。")

            if not criteria:
                raise TodoError("任务完成条件不能为空。")

            item = TodoItem(
                id=self._next_id + len(created),
                content=content,
                completion_criteria=criteria,
                verification=draft.verification,
            )

            created.append(item)

        # 全部任务校验通过后，再正式保存并推进 ID。
        for item in created:
            self._items[item.id] = item

        self._next_id += len(created)

        return tuple(created)

    def update(
        self,
        updates: list[TodoUpdate],
    ) -> tuple[TodoItem, ...]:
        """批量更新任务，任意一项失败时保留原始状态。"""

        if not updates:
            raise TodoError("至少需要更新一个任务。")

        # 在副本中完成整批更新，避免部分成功。
        candidate = self._items.copy()

        updated: list[TodoItem] = []
        seen: set[int] = set()

        for update in updates:
            if update.id in seen:
                raise TodoError(
                    f"同一批更新中任务 ID 重复：{update.id}"
                )

            seen.add(update.id)

            current = candidate.get(update.id)

            if current is None:
                raise TodoError(
                    f"任务不存在：{update.id}"
                )

            if update.status not in ALLOWED_TRANSITIONS[current.status]:
                raise TodoError(
                    f"任务 {update.id} 不能从 "
                    f"{current.status.value} 转换为 "
                    f"{update.status.value}。"
                )

            reason = (
                update.blocked_reason.strip()
                if update.blocked_reason is not None
                else None
            )

            if update.status == TodoStatus.BLOCKED:
                if not reason:
                    raise TodoError(
                        f"任务 {update.id} 需要提供阻塞原因。"
                    )

            elif reason:
                raise TodoError(
                    "只有已阻塞的任务可以提供阻塞原因。"
                )

            # 创建新的任务对象，避免修改原始集合中的对象。
            item = replace(
                current,
                status=update.status,
                blocked_reason=reason or None,
            )

            candidate[item.id] = item
            updated.append(item)

        # 检查整批更新完成后的状态，允许一次切换当前任务。
        active_count = sum(
            item.status == TodoStatus.IN_PROGRESS
            for item in candidate.values()
        )

        if active_count > 1:
            raise TodoError(
                "同一时间最多只能有一个进行中的任务。"
            )

        self._items = candidate

        return tuple(updated)

    def list_items(self) -> tuple[TodoItem, ...]:
        """返回当前任务清单的只读快照。"""

        return tuple(self._items.values())

    def is_complete(self) -> bool:
        """判断已有任务是否全部标记为完成。"""

        return bool(self._items) and all(
            item.status == TodoStatus.COMPLETED
            for item in self._items.values()
        )

    def has_actionable_items(self) -> bool:
        """判断是否仍有待处理或进行中的任务。"""

        return any(
            item.status in (
                TodoStatus.PENDING,
                TodoStatus.IN_PROGRESS,
            )
            for item in self._items.values()
        )
