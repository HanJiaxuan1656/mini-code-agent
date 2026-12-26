from collections.abc import Callable
from pathlib import Path

from openai.types.chat import ChatCompletionMessageParam

from mini_agent.agent.messages import build_assistant_message
from mini_agent.agent.tool_executor import execute_tool_call
from mini_agent.llm.client import LLMClient
from mini_agent.llm.exceptions import IncompleteResponseError
from mini_agent.llm.schemas import (
    ChatResult,
    StreamFinished,
    TextDelta,
    TokenUsage,
)
from mini_agent.tools.definitions import TOOL_DEFINITIONS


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
    on_text: Callable[[str], None],
    on_step_finished: Callable[[int, TokenUsage | None], None],
    on_tool: Callable[[str], None],
    max_steps: int = 10,
) -> None:
    """执行一轮 Agent 任务，将完整消息追加到临时 messages 中。"""

    if max_steps < 1:
        raise ValueError("max_steps 必须大于零。")

    for step in range(1, max_steps + 1):

        # 1. 请求模型，获取本次决策
        result = await _generate_step(
            client=client,
            messages=messages,
            enable_tools=workspace is not None,
            on_text=on_text,
        )

        # 将本次模型调用的用量交给 CLI 展示
        on_step_finished(step, result.usage)

        # 2. 没有工具调用，说明模型准备结束本轮任务
        if not result.tool_calls:

            if not result.content.strip():
                raise IncompleteResponseError(
                    "模型未返回有效文本。"
                )

            # 保存最终回答
            messages.append(build_assistant_message(result))
            return

        # 未启用工具时，即使模型意外请求调用工具，也拒绝执行
        if workspace is None:
            raise IncompleteResponseError(
                "当前未指定工作区，无法执行工具调用。"
            )

        # 最后一步仍要求调用工具，已经没有下一次模型决策机会
        if step == max_steps:
            raise MaxStepsExceededError(
                f"已达到最大步数 {max_steps}，任务尚未完成。"
            )

        # 3. 先保存模型发起工具调用的 assistant 消息
        messages.append(build_assistant_message(result))

        # 4. 逐个执行模型请求的工具
        for call in result.tool_calls:

            # 通知 CLI 当前正在执行哪个工具
            on_tool(call.name)

            tool_message = execute_tool_call(
                call,
                workspace=workspace,
            )

            # 5. 将执行结果加入上下文
            messages.append(tool_message)

        # 下一次循环会携带最新的 messages 再次请求模型