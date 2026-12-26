from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict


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

    # 只有当 execute 有具体实现时，工具类才能实例化。这个实现也可以从父类继承。
    # * 要求调用方显式写出 workspace=...，由执行器传入用户选定的工作区。
    @abstractmethod
    def execute(self, *, workspace: Path) -> str:
        """执行工具并返回文本结果。"""

        ...  # 这里用省略号占位，实际操作由具体工具完成。
