class ToolError(Exception):
    """所有工具异常的基础类型。"""


class ToolInputError(ToolError):
    """工具输入参数不符合要求。"""


class ToolPermissionError(ToolError):
    """工具操作超出允许的权限范围。"""


class ToolExecutionError(ToolError):
    """工具执行过程中发生错误。"""