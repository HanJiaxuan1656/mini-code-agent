from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class Action(StrEnum):
    """工具希望执行的操作类型。"""

    # 查看目录结构、文件名称和路径。
    # 该权限不包含读取文件正文的能力。
    LIST = "list"

    # 读取文件内容。
    # ReadFile 和 Grep 在读取正文前都需要检查此权限。
    READ = "read"

    # 修改或创建文件，后续 Write 和 Edit 工具使用。
    WRITE = "write"

    # 当前仅允许申请在工作区根目录运行固定测试计划。
    EXECUTE = "execute"

    # 管理当前任务的内存清单，不涉及工作区文件读写。
    TODO = "todo"


class Decision(StrEnum):
    """权限系统可以做出的三种决策。"""

    # 允许执行，无需用户确认
    ALLOW = "allow"

    # 需要用户明确同意后才能执行
    ASK = "ask"

    # 禁止执行，不向用户申请放行
    DENY = "deny"


class ReadScope(StrEnum):
    """用户明确同意的文件读取范围。"""

    ONCE = "once"
    TASK = "task"
    SESSION = "session"


@dataclass(frozen=True)
class PermissionRequest:
    """描述工具希望执行的操作。

    由具体工具创建，交给权限模块进行判断。
    """

    # 操作类型，例如 Action.READ
    action: Action

    # 模型提供的原始相对路径。
    # 保留原始字符串，后续由工作区模块统一校验和解析。
    # 非文件类操作可能没有路径，所以允许为 None。
    path: str | None = None

    # 仅说明读取用途，不改变权限规则和授权范围。
    for_write_preview: bool = False


@dataclass(frozen=True)
class PermissionResult:
    """权限模块返回的判断结果。"""

    # 最终决策，例如 Decision.ALLOW
    decision: Decision

    # 做出该决策的原因。
    # CLI 可以展示给用户，拒绝时也可以生成工具错误消息。
    reason: str

    # 经过工作区边界检查的实际目标路径。
    # 后续文件工具应使用这个已检查的目标执行操作。
    # 对于没有文件目标的操作或被拒绝的请求，可以为空。
    target: Path | None = None
