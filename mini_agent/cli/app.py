import asyncio
import sys
from pathlib import Path

from openai.types.chat import ChatCompletionMessageParam

from mini_agent.agent.loop import MaxStepsExceededError, run_agent
from mini_agent.llm.client import LLMClient
from mini_agent.llm.exceptions import IncompleteResponseError, LLMError
from mini_agent.llm.schemas import TokenUsage
from mini_agent.llm.usage import SessionUsage

def print_usage(
    step: int,
    usage: TokenUsage | None,
    stats: SessionUsage,
) -> None:
    """展示当前决策步骤的用量和整个会话的累计用量。"""

    if usage is None:
        token_info = "Token 用量未知"
    else:
        token_info = (
            f"输入 {usage.input_tokens} | "
            f"输出 {usage.output_tokens} | "
            f"总计 {usage.total_tokens}"
        )

    print(
        f"[步骤 {step}] {token_info} | "
        f"耗时 {stats.last_duration:.2f}s"
    )

    print(
        f"[会话] 请求 {stats.request_count} 次 | "
        f"重试 {stats.retry_count} 次 | "
        f"已知 Token {stats.total_tokens} | "
        f"累计耗时 {stats.total_duration:.2f}s"
    )

    if stats.unknown_usage_count > 0:
        print(
            f"[提示] 存在 {stats.unknown_usage_count} 次请求"
            "未获取 Token 用量"
        )

# 承担终端文本展示的职责
def run_cli(
    runner: asyncio.Runner,
    client: LLMClient,
    *,
    workspace: Path | None,
) -> int:
    """启动终端对话循环，维护当前会话的消息历史。"""

    history: list[ChatCompletionMessageParam] = []

    print("Mini Coding Agent 已启动，输入 /exit 退出。")

    if workspace is None:
        print("[模式] 普通对话，未启用文件工具。")
    else:
        print(f"[工作区] {workspace}")
        print("[模式] Agent，已启用只读文件工具。")

    # 标记当前模型步骤是否已经输出过正文
    has_text = False

    def on_text(content: str) -> None:
        """实时展示模型返回的文本片段。"""

        nonlocal has_text  # # ← 声明要改的是外层那个 has_text 而不是在里面又建一个局部变量

        # 第一个文本片段到达时再打印前缀
        if not has_text:
            print("助手：", end="", flush=True)
            has_text = True

        print(content, end="", flush=True)

    def on_step_finished(
        step: int,
        usage: TokenUsage | None,
    ) -> None:
        """一次模型决策完成后，展示用量统计。"""

        nonlocal has_text

        if has_text:
            print()

        has_text = False

        print_usage(step, usage, client.usage)

    def on_tool(name: str) -> None:
        """展示 Agent 即将执行的工具。"""

        print(f"[工具调用] {name}")

    while True:
        try:
            user_input = input("\n你：").strip()

        except (KeyboardInterrupt, EOFError):
            print("\n已退出 Mini Coding Agent。")
            break

        if user_input == "/exit":
            break

        if not user_input:
            continue

        user_message: ChatCompletionMessageParam = {
            "role": "user",
            "content": user_input,
        }

        # 本轮使用独立的临时消息列表
        messages = [*history, user_message]

        try:
            # 执行完整的 Agent Loop
            runner.run(
                run_agent(
                    client=client,
                    messages=messages,
                    workspace=workspace,
                    on_text=on_text,
                    on_step_finished=on_step_finished,
                    on_tool=on_tool,
                )
            )

        except KeyboardInterrupt:
            print("\n[已停止本轮任务]")
            continue

        except MaxStepsExceededError as exc:
            print(f"\n[步数限制] {exc}", file=sys.stderr)
            continue

        except IncompleteResponseError as exc:
            print(f"\n[回答未完成] {exc}", file=sys.stderr)
            continue

        except LLMError as exc:
            print(f"\n[模型错误] {exc}", file=sys.stderr)
            continue

        finally:
            # 避免中断或异常影响下一轮的文本展示
            has_text = False

        # 只有整个 Agent Loop 成功结束，才更新正式历史
        history = messages

    return 0