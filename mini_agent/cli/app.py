import asyncio
import sys

from openai.types.chat import ChatCompletionMessageParam

from mini_agent.llm.client import LLMClient
from mini_agent.llm.exceptions import IncompleteResponseError, LLMError
from mini_agent.llm.schemas import (
    ChatResult,
    StreamFinished,
    TextDelta,
    TokenUsage,
)
from mini_agent.llm.usage import SessionUsage

def print_usage(
    usage: TokenUsage | None,
    stats: SessionUsage,
) -> None:
    """在终端展示本轮模型调用的 Token 用量。"""

    # 本轮成功响应的 Token 用量
    if usage is None:
        token_info = "Token 用量未知"
    else:
        token_info = (
            f"输入 {usage.input_tokens} | "
            f"输出 {usage.output_tokens} | "
            f"总计 {usage.total_tokens}"
        )

    print(f"[本轮] {token_info} | 耗时 {stats.last_duration:.2f}s")

    # 当前会话的累计统计
    print(
        f"[会话] 请求 {stats.request_count} 次 | "
        f"重试 {stats.retry_count} 次 | "
        f"已知 Token {stats.total_tokens} | "
        f"累计耗时 {stats.total_duration:.2f}s"
    )

    # 明确提示统计数据可能不完整
    if stats.unknown_usage_count > 0:
        print(
            f"[提示] 存在 {stats.unknown_usage_count} 次请求未获取 Token 用量"
        )

# 承担终端文本展示的职责
# 异步函数，generate_answer(...) 返回协程对象，await generate_answer(...) 等这个协程执行完成后，拿到它 return 的值
async def generate_answer(
    client: LLMClient,
    messages: list[ChatCompletionMessageParam],
) -> ChatResult:
    """执行一轮流式生成，实时展示文本并返回完整回答。"""

    chunks: list[str] = []
    # 保存流式结束事件，后续从中提取用量和结束原因
    finished: StreamFinished | None = None

    print("助手：", end="", flush=True)

    try:
        async for event in client.chat_stream(messages):

            if isinstance(event, TextDelta):
                # 文本事件：立即打印，并保存完整回答所需的片段
                print(event.content, end="", flush=True)
                chunks.append(event.content)

            elif isinstance(event, StreamFinished):
                # 结束事件：保存本轮的结束原因和 Token 用量
                finished = event

    finally:
        # 正常完成、请求异常或用户中断时都进行换行
        print()

    # 防御性检查：只有收到结束事件才能认为本轮完成
    if finished is None:
        raise IncompleteResponseError("未收到完整的流式结束事件。")

    # 将流式文本和结束事件组装为统一的模型响应
    return ChatResult(
        content="".join(chunks),
        finish_reason=finished.finish_reason,
        usage=finished.usage,
        tool_calls=finished.tool_calls,
    )


def run_cli(
    runner: asyncio.Runner,
    client: LLMClient,
) -> int:
    """启动终端对话循环，维护当前会话的消息历史。"""
    history: list[ChatCompletionMessageParam] = []

    print("Mini Coding Agent 已启动，输入 /exit 退出。")

    while True:
        try:
            user_input = input("\n你：").strip()
        except (KeyboardInterrupt, EOFError):
            # 等待输入时按 Ctrl+C 或遇到输入流结束，正常退出程序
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

        # 有 history 和 messages 两个列表 只有在这一轮完整跑完之后，才把整个加入history列表
        # 假设模型超时了，最后用户的消息没有回答，如果用户重新输入，历史中就可能出现重复问题或者未完成的轮次。
        messages = [*history, user_message]

        try:
            # 每轮创建独立的生成任务，但共享同一个模型客户端
            result = runner.run(
                generate_answer(
                    client=client,
                    messages=messages,
                )
            )

        except KeyboardInterrupt:
            # 取消本轮生成，跳过历史消息更新
            print("[已停止本轮生成]")
            continue

        except IncompleteResponseError as exc:
            # 保留终端中已经显示的内容，但不将残缺回答写入历史
            print(f"[回答未完成] {exc}", file=sys.stderr)
            continue


        except LLMError as exc:

            # 统一处理模型模块异常，保持已有对话历史不变
            print(f"[模型错误] {exc}", file=sys.stderr)
            continue

        # 展示本轮实际获取到的 Token 用量
        # 同时展示本轮响应和客户端累计统计
        print_usage(result.usage, client.usage)

        if not result.content.strip():
            print("模型未返回有效文本。", file=sys.stderr)
            continue

        # 历史消息只保存对话正文，不保存 Token 用量等统计信息
        history.append(user_message)
        history.append({
            "role": "assistant",
            "content": result.content,
        })

    return 0