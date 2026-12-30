from dataclasses import dataclass, field

from mini_agent.agent.todo import TodoManager
from mini_agent.agent.verification import VerificationState


@dataclass
class TurnState:
    """单轮用户任务共享的运行状态。"""

    todos: TodoManager = field(
        default_factory=TodoManager,
    )

    verification: VerificationState = field(
        default_factory=VerificationState,
    )