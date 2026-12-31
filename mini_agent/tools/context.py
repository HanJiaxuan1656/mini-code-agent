from dataclasses import dataclass
from pathlib import Path

from mini_agent.agent.events import AgentEvents
from mini_agent.agent.state import TurnState
from mini_agent.changes.manager import ChangeManager
from mini_agent.execution.schemas import ExecutionPlan, Executor
from mini_agent.permissions.manager import PermissionManager


@dataclass(frozen=True)
class ToolContext:
    """保存一次工具调用所需的运行时信息。

    ToolContext 由工具执行器创建，具体工具负责使用。
    这些字段由程序控制，不会作为工具参数暴露给模型。
    """

    # 用户启动 Agent 时指定的工作区根目录。
    #
    # 例如用户执行：
    # python main.py --workspace D:\\project
    #
    # 那么 workspace 就是这个项目的根目录。
    # 目录遍历和文件搜索过程中需要它来检查工作区边界。
    workspace: Path

    # 权限模块检查并批准的实际操作目标。
    #
    # 对于 read_file，它是需要读取的文件。
    # 对于 list_directory、glob 是起始目录；grep 也可直接指定文件。
    #
    # 后续可能存在不需要文件路径的工具，
    # 因此类型允许为 None。
    target: Path | None

    # 当前 Agent 任务使用的事件及交互接口。
    #
    # 具体工具无需直接使用 input() 或依赖 Rich 终端。
    # 当工具执行过程中需要额外授权时，
    # 可以通过该接口请求交互层处理。
    events: AgentEvents

    # 同一个工作区会话共享修改管理器，以保留最近一次撤销记录。
    changes: ChangeManager | None = None

    # Grep 在遍历过程中与单文件读取共享授权。
    permissions: PermissionManager | None = None

    # 只有经用户确认的测试调用才会收到计划和执行器。
    test_plan: ExecutionPlan | None = None
    executor: Executor | None = None

    # 写入检查时的文件存在状态。None 表示未进行写入检查。
    write_target_existed: bool | None = None

    # 本轮所有工具共享任务清单和验证状态。
    # 独立调用工具时允许不提供完整的 Agent 任务状态。
    state: TurnState | None = None
