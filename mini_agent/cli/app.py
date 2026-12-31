import asyncio
from pathlib import Path

from openai.types.chat import ChatCompletionMessageParam
from rich.console import Console

from mini_agent.agent.loop import MaxStepsExceededError, run_agent
from mini_agent.cli.display import (
    ToolStats,
    TurnDisplay,
    print_session_usage,
    print_welcome,
)
from mini_agent.cli.input import TerminalInput
from mini_agent.llm.client import LLMClient
from mini_agent.llm.exceptions import (
    IncompleteResponseError,
    LLMError,
)
from mini_agent.changes.manager import ChangeManager
from mini_agent.permissions.manager import PermissionManager
from mini_agent.tools.exceptions import ToolError


def run_cli(
    runner: asyncio.Runner,
    client: LLMClient,
    *,
    workspace: Path | None,
    verbose: bool = False,
) -> int:
    """启动终端对话循环，维护当前会话历史。"""

    history: list[ChatCompletionMessageParam] = []

    # 修改记录需要跨越多轮对话，因此在会话开始时创建一次。
    changes = ChangeManager(workspace) if workspace is not None else None
    permissions = PermissionManager()

    # 普通终端输出
    console = Console(
        highlight=False,
        markup=False,
    )

    # 错误信息仍然输出到标准错误流
    error_console = Console(
        stderr=True,
        highlight=False,
        markup=False,
    )

    # 当前会话累计任务数与工具调用次数
    terminal = TerminalInput(console)
    turns = 0
    tools = ToolStats()

    # 展示启动信息
    print_welcome(
        console,
        model=client.config.model,
        workspace=workspace,
        verbose=verbose,
    )

    while True:
        try:
            console.print()
            user_input = terminal.read_message()
            # 多行正文及直接粘贴的内容不能触发本地命令。
            command = "" if terminal.literal or "\n" in user_input else user_input.strip()

        except (KeyboardInterrupt, EOFError):
            console.print()

            console.print(
                "已退出 Mini Coding Agent。",
                style="dim",
            )
            break

        if command == "/exit":
            console.print(
                "已退出 Mini Coding Agent。",
                style="dim",
            )
            break

        if not user_input.strip():
            continue

        # 先处理本地命令
        if command == "/usage":
            print_session_usage(
                console,
                client.usage,
                turns,
                tools,
            )
            continue

        if command == "/undo":
            if changes is None:
                console.print(
                    "  当前未指定工作区，无法撤销文件修改。",
                    style="yellow",
                )
                continue

            try:
                changes.undo()

            except ToolError as exc:
                error_console.print(
                    f"  撤销失败：{exc}",
                    style="red",
                    markup=False,
                )

            else:
                console.print(
                    "  已撤销最近一次文件修改。",
                    style="green",
                )

                # 同步文件状态变化，避免模型继续依赖撤销前的内容。
                history.append({
                    "role": "user",
                    "content": (
                        "我已通过本地 /undo 命令撤销最近一次成功的文件修改。"
                        "后续涉及该文件时，请重新读取当前内容。"
                    ),
                })

            continue

        user_message: ChatCompletionMessageParam = {
            "role": "user",
            "content": user_input,
        }

        # 本轮任务使用临时消息列表
        messages = [*history, user_message]

        turns += 1

        # 每轮任务创建独立的展示对象
        display = TurnDisplay(
            console,
            client.usage,
            verbose=verbose,
            tools=tools,
            terminal=terminal,
        )

        error: str | None = None
        error_style = "red"

        try:
            runner.run(
                run_agent(
                    client=client,
                    messages=messages,
                    workspace=workspace,
                    events=display,
                    changes=changes,
                    permissions=permissions,
                )
            )

        except KeyboardInterrupt:
            # 主循环已补齐当前批次。未收齐的流式回答从未加入 messages。
            messages.append({
                "role": "assistant",
                "content": (
                    "用户按 Ctrl+C 中断了本轮任务。已执行的操作不会自动回滚。"
                    "继续前请核对实际状态，勿自动重放工具。"
                ),
            })
            history = messages
            error = "已中断本轮任务，历史已保留。已执行的操作不会自动回滚。"
            error_style = "yellow"

        except MaxStepsExceededError as exc:
            error = str(exc)
            error_style = "yellow"

            # 此时只包含已配对的工具消息，用本地中止说明结束本轮。
            messages.append({
                "role": "assistant",
                "content": "已达到最大步数限制，本轮任务中止，任务尚未完成。",
            })
            history = messages

        except IncompleteResponseError as exc:
            error = f"回答未完成：{exc}"

        except LLMError as exc:
            error = f"模型错误：{exc}"

        else:
            history = messages

        finally:
            # 确保动画和流式文本正确收尾
            display.close_step()

            if error is not None:
                error_console.print(
                    f"  ! {error}",
                    style=error_style,
                )

            # 每轮任务只展示一次汇总
            display.print_summary()

    return 0
