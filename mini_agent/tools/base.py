from abc import ABC, abstractmethod
from collections.abc import Awaitable
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from mini_agent.permissions.schemas import Action, PermissionRequest
from mini_agent.tools.context import ToolContext


class Tool(BaseModel, ABC):
    """所有 Agent 工具的基础类型。"""

    model_config = ConfigDict(
        # 子类只需声明允许模型填写的字段。比如 read_file 只声明 path，
        # 模型额外提交 workspace 时，Pydantic 会拒绝整次参数校验。
        extra="forbid",

        # 按字段声明的类型严格校验。例如 path 必须是字符串，传入数字会报错。
        strict=True,
    )

    # 注册表在创建实例之前就要读取名称和描述，例如 ReadFileTool.tool_name。
    # ClassVar 将它们标为类属性，Pydantic 生成参数 Schema 时会跳过这两个属性。
    tool_name: ClassVar[str]
    description: ClassVar[str]
    # 复合工具还会执行的操作，交给前置 Hook 检查，不对模型暴露。
    additional_actions: ClassVar[tuple[Action, ...]] = ()

    def summary(self) -> str:
        """返回适合在终端展示的参数摘要。"""

        # 默认只显示工具名。子类可以选择适合公开的参数，例如读取文件的相对路径。
        return ""


    @abstractmethod
    def permission_request(self) -> PermissionRequest:
        """声明当前工具希望执行的操作。

        每个具体工具都必须实现这个方法。
        工具只负责描述自己的操作，最终权限由执行器统一判断。
        """

        ...

    @abstractmethod
    def execute(self, *, context: ToolContext) -> str | Awaitable[str]:
        """执行已经获得初始授权的工具操作。

        context 由工具执行器创建，包含工作区根目录、
        已授权的操作目标以及当前任务的事件接口。

        对于只操作一个目标的工具，可以直接使用 context.target。

        对于目录遍历和内容搜索等涉及多个目标的工具，
        在访问新发现的目标之前仍需检查相应权限。
        """

        ...
