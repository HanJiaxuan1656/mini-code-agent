import asyncio
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from openai.types.chat import ChatCompletionMessageParam

from mini_agent.agent.completion import check_completion
from mini_agent.agent.events import AgentEvents
from mini_agent.agent.hooks import ToolHooks
from mini_agent.agent.messages import build_assistant_message, build_request_messages
from mini_agent.agent.state import TurnState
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
    on_text: Callable[[str], None] | None,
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
            if on_text is not None:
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
    max_steps: int = 100,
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
    # 同一轮的所有模型决策和工具调用共享任务清单与验证记录。
    state = TurnState()

    if workspace is not None and executor is None:
        executor = LocalExecutor()

    check = check_completion(state)
    reminded = False
    warning_sent = False
    reminder: str | None = None
    for step in range(1, max_steps + 1):
        # 同步工具结束时可能已有待处理的 Ctrl+C，先交还事件循环。
        await asyncio.sleep(0)
        # 普通对话不注入工作区规则，验收提醒只影响下一次模型请求。
        request_messages = messages
        if workspace is not None:
            request_messages = build_request_messages(messages, reminder=reminder)
            reminder = None

        # 等待网络响应之前，先通知 CLI。
        events.on_step_started(step, max_steps)
        reason = "error"
        try:
            result = await _generate_step(
                client=client,
                messages=request_messages,
                enable_tools=workspace is not None,
                # 本步调用执行之前，清单状态不会随文本片段变化。
                on_text=events.on_text if check.can_report_success else None,
            )

            if not check.can_report_success:
                if result.tool_calls:
                    # 保留工具请求和 ID，舍弃有可能提前宣告完成的旁白。
                    result = replace(result, content="")
                elif check.satisfied:
                    # 仅有警告时保留分析正文，先展示实际结果，历史与终端一致。
                    if result.content.strip():
                        result = replace(result, content=f"{check.warning_text}\n\n{result.content}")
                        events.on_text(result.content)
                elif check.should_continue and not reminded and step + 1 < max_steps:
                    # 下一步必须还能执行工具，且至少留一步给最终回答。
                    reminder = check.reminder()
                    reminded = True
                else:
                    result = replace(result, content=check.summary(state))
                    events.on_text(result.content)

            # 此时流已经读完，客户端已经记录了本次请求的用量和耗时。
            reason = result.finish_reason
            events.on_model_finished()

            if reminder is not None:
                events.on_completion_reminder()
                continue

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

            previous_items = state.todos.list_items()
            batch_start = len(messages)
            active_id = None
            try:
                messages.append(build_assistant_message(result))
                for call in result.tool_calls:
                    # 文件工具可能全程同步执行，下一项开始前必须允许取消。
                    await asyncio.sleep(0)
                    active_id = call.id
                    tool_message = await execute_tool_call(
                        call,
                        workspace=workspace,
                        events=events,
                        hooks=hooks,
                        state=state,
                        changes=changes,
                        permissions=permissions,
                        executor=executor,
                    )
                    messages.append(tool_message)
                    active_id = None
            except (asyncio.CancelledError, KeyboardInterrupt):
                # 同批串行返回，已有结果一定是前缀。只补本批缺失项，不重放工具。
                if len(messages) > batch_start:
                    completed = len(messages) - batch_start - 1
                    for missing in result.tool_calls[completed:]:
                        messages.append({
                            "role": "tool",
                            "tool_call_id": missing.id,
                            "content": (
                                "调用中断，无法确认最终结果。继续前请核对实际状态，勿盲目重复操作。"
                                if missing.id == active_id
                                else "本轮已中断，此调用未执行。"
                            ),
                        })
                raise

            # 同批更新只展示一次，后续写入也可能让已通过的验证失效。
            items = state.todos.list_items()
            previous_check = check
            check = check_completion(state)
            if items and (items != previous_items or check != previous_check):
                events.on_todo_progress(items, check)
            # 随下一次正常请求提醒一次，不增加决策次数，也不消耗清单未完成时的提醒。
            if check.warnings and not warning_sent:
                reminder = check.warning_reminder()
                warning_sent = True
        except (asyncio.CancelledError, KeyboardInterrupt):
            reason = "interrupted"
            raise
        except Exception:
            reason = "error"
            raise
        finally:
            # 正常返回、继续下一步或中断时，都在本步最后一次性汇总。
            events.on_step_finished(reason)
