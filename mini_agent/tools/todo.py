import json
from abc import abstractmethod
from dataclasses import asdict
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from mini_agent.agent.todo import (
    TodoDraft,
    TodoError,
    TodoItem,
    TodoManager,
    TodoStatus,
    TodoUpdate,
    VerificationRequirement,
)
from mini_agent.permissions.schemas import Action, PermissionRequest
from mini_agent.tools.base import Tool
from mini_agent.tools.context import ToolContext
from mini_agent.tools.exceptions import (
    ToolExecutionError,
    ToolInputError,
)


class TodoCreateInput(BaseModel):
    """模型创建单条任务时提交的参数。"""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    content: str = Field(
        min_length=1,
        max_length=300,
        description="需要完成的具体任务。",
    )

    completion_criteria: str = Field(
        min_length=1,
        max_length=500,
        description="判断该任务已经完成的具体条件。",
    )
    verification: VerificationRequirement = Field(
        strict=False,
        description=(
            "逐项必填，创建后不可更改。要求当前版本测试通过选 tests，"
            "还要求本轮修改文件并在修改后通过测试选 change_and_tests。"
            "仅当验收无需测试通过时选 none，例如只复现失败或分析原因。"
        ),
    )


class TodoUpdateInput(BaseModel):
    """模型更新单条任务时提交的参数。"""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    id: int = Field(
        ge=1,
        description="需要更新的任务 ID。",
    )

    # 模型提交 JSON 字符串，由 Pydantic 转换为枚举。
    status: TodoStatus = Field(
        strict=False,
        description="任务更新后的目标状态。",
    )

    blocked_reason: str | None = Field(
        default=None,
        max_length=500,
        description="任务进入 blocked 状态时必须提供阻塞原因。",
    )


class TodoTool(Tool):
    """所有 Todo 工具共享的权限声明和执行流程。"""

    def permission_request(self) -> PermissionRequest:
        return PermissionRequest(
            action=Action.TODO,
        )

    @abstractmethod
    def apply(
        self,
        manager: TodoManager,
    ) -> tuple[TodoItem, ...]:
        """由具体工具决定如何操作任务清单。"""

        ...

    def execute(self, *, context: ToolContext) -> str:
        if context.state is None:
            raise ToolExecutionError(
                "当前调用未提供任务状态。"
            )

        try:
            items = self.apply(context.state.todos)

        except TodoError as exc:
            # 任务管理器保持独立，在工具边界转换异常。
            raise ToolInputError(str(exc)) from exc

        # 创建和更新只返回受影响的任务，查询返回完整清单。
        return json.dumps(
            [asdict(item) for item in items],
            ensure_ascii=False,
            separators=(",", ":"),
        )


class TodoCreateTool(TodoTool):
    """批量创建任务。"""

    tool_name: ClassVar[str] = "todo_create"

    description: ClassVar[str] = (
        "为当前多步骤任务批量创建待办事项。"
        "用户要求计划时先列清单再写入。按可独立验收的目标拆分，例如更新文档与清理文件分开。"
        "简单任务无需创建清单。"
        "任务 ID 由程序分配，默认状态为 pending。"
        "每项都要声明 verification，验收条件要求测试通过时禁止选 none。"
        "不要重复创建已有任务。"
    )

    items: list[TodoCreateInput] = Field(
        min_length=1,
        max_length=20,
        description="本次需要创建的任务列表。",
    )

    def summary(self) -> str:
        return f"{len(self.items)} 个任务"

    def apply(
        self,
        manager: TodoManager,
    ) -> tuple[TodoItem, ...]:

        drafts = [
            TodoDraft(
                content=item.content,
                completion_criteria=item.completion_criteria,
                verification=item.verification,
            )
            for item in self.items
        ]

        return manager.create(drafts)


class TodoUpdateTool(TodoTool):
    """批量更新已有任务的状态。"""

    tool_name: ClassVar[str] = "todo_update"

    description: ClassVar[str] = (
        "根据任务 ID 批量更新当前任务清单。"
        "开始处理时将 pending 或 blocked 更新为 in_progress。"
        "满足完成条件后才能将 in_progress 更新为 completed。"
        "需要重新处理时可将 completed 更新为 in_progress。"
        "缺少工具、授权或必要信息时标为 blocked 并提供 blocked_reason，"
        "可直接从 pending、in_progress 或误勾选的 completed 转入。"
        "同一时间最多一个任务处于进行中。"
        "开始工作前及时更新，禁止 pending 直达 completed 或事后集中补录。"
        "优先批量完成上一项并开始下一项，可同批调用不依赖结果的工具。"
        "等待实际结果后再勾选，不能预判同批工具成功。"
        "同一批更新中的任务 ID 不能重复。"
    )

    updates: list[TodoUpdateInput] = Field(
        min_length=1,
        max_length=20,
        description="本次需要更新的任务状态列表。",
    )

    def summary(self) -> str:
        return f"更新 {len(self.updates)} 个任务"

    def apply(
        self,
        manager: TodoManager,
    ) -> tuple[TodoItem, ...]:

        updates = [
            TodoUpdate(
                id=item.id,
                status=item.status,
                blocked_reason=item.blocked_reason,
            )
            for item in self.updates
        ]

        return manager.update(updates)


class TodoListTool(TodoTool):
    """查询当前任务清单。"""

    tool_name: ClassVar[str] = "todo_list"

    description: ClassVar[str] = (
        "查询当前用户任务的完整待办清单，"
        "包括任务 ID、描述、状态、完成条件和阻塞原因。"
        "无需参数。"
    )

    def apply(
        self,
        manager: TodoManager,
    ) -> tuple[TodoItem, ...]:

        return manager.list_items()
