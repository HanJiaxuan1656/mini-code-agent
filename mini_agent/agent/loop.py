from collections.abc import Callable
from pathlib import Path

from openai.types.chat import ChatCompletionMessageParam

from mini_agent.agent.events import AgentEvents
from mini_agent.agent.hooks import ToolHooks
from mini_agent.agent.messages import build_assistant_message
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.llm.client import LLMClient
from mini_agent.llm.exceptions import IncompleteResponseError
from mini_agent.llm.schemas import (
    ChatResult,
    StreamFinished,
    TextDelta,
)
from mini_agent.tools.definitions import TOOL_DEFINITIONS
from mini_agent.changes.manager import ChangeManager
from mini_agent.execution.local import LocalExecutor
from mini_agent.execution.schemas import Executor
from mini_agent.permissions.manager import PermissionManager


class MaxStepsExceededError(Exception):
    """Agent 达到最大决策步数，仍未获得最终回答。"""


async def _generate_step(
    client: LLMClient,
    messages: list[ChatCompletionMessageParam],
    *,
    enable_tools: bool,
    on_text: Callable[[str], None],
) -> ChatResult:
    """执行一次模型调用，收集流式文本和工具调用信息。"""

    chunks: list[str] = []
    finished: StreamFinished | None = None

    # 只有指定工作区时才向模型提供工具
    tools = TOOL_DEFINITIONS if enable_tools else None

    async for event in client.chat_stream(
        messages,
        tools=tools,
    ):
        if isinstance(event, TextDelta):
            # 将文本片段交给调用方展示
            on_text(event.content)

            # 同时保存文本，供后续构造完整消息
            chunks.append(event.content)

        elif isinstance(event, StreamFinished):
            finished = event

    if finished is None:
        raise IncompleteResponseError(
            "未收到完整的流式结束事件。"
        )

    return ChatResult(
        content="".join(chunks),
        finish_reason=finished.finish_reason,
        usage=finished.usage,
        tool_calls=finished.tool_calls,
    )


async def run_agent(
    client: LLMClient,
    messages: list[ChatCompletionMessageParam],
    *,
    workspace: Path | None,
    events: AgentEvents | None = None,
    hooks: ToolHooks | None = None,
    changes: ChangeManager | None = None,
    permissions: PermissionManager | None = None,
    executor: Executor | None = None,
    max_steps: int = 10,
) -> None:
    """执行一轮任务，在临时 messages 中保存完整消息。"""

    if max_steps < 1:
        raise ValueError("max_steps 必须大于零。")

    if events is None:
        events = AgentEvents()

    if permissions is None:
        permissions = PermissionManager()

    # 每次用户提问开启新任务，同轮的所有模型步骤共享读取授权。
    permissions.begin_task()
    if workspace is not None and executor is None:
        executor = LocalExecutor()

    for step in range(1, max_steps + 1):
        # 等待网络响应之前，先通知 CLI。
        events.on_step_started(step)
        result = await _generate_step(
            client=client,
            messages=messages,
            enable_tools=workspace is not None,
            on_text=events.on_text,
        )

        # 此时流已经读完，客户端已经记录了本次请求的用量和耗时。
        events.on_step_finished(result.finish_reason)

        if not result.tool_calls:
            if not result.content.strip():
                raise IncompleteResponseError("模型未返回有效文本。")
            messages.append(build_assistant_message(result))
            return

        if workspace is None:
            raise IncompleteResponseError(
                "当前未指定工作区，无法执行工具调用。"
            )

        if step == max_steps:
            # 在记录末步请求之前停止，确保历史中的工具调用都有对应结果。
            raise MaxStepsExceededError(f"已达到最大步数 {max_steps}，本轮已停止。")

        messages.append(build_assistant_message(result))

        for call in result.tool_calls:
            # 本轮各步和同批调用共用调用方提供的 Hook。
            tool_message = await execute_tool_call(
                call,
                workspace=workspace,
                events=events,
                hooks=hooks,
                changes=changes,
                permissions=permissions,
                executor=executor,
            )

            messages.append(tool_message)
