from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from mini_agent.permissions.schemas import PermissionRequest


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
    def execute(self, *, target: Path | None) -> str:
        """执行已经获得授权的工具操作。

        target 是权限模块检查后得到的实际目标路径，
        由工具执行器传入，模型不能直接提供这个参数。

        非文件类工具可以没有目标路径，因此允许为 None。
        """

        ...
