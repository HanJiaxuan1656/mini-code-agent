import asyncio
import sys

from openai import APIError
from openai.types.chat import ChatCompletionMessageParam

from mini_agent.llm.client import LLMClient
from mini_agent.llm.exceptions import IncompleteResponseError


# 承担终端文本展示的职责
# 异步函数，generate_answer(...) 返回协程对象，await generate_answer(...) 等这个协程执行完成后，拿到它 return 的值
async def generate_answer(
    client: LLMClient,
    messages: list[ChatCompletionMessageParam],
) -> str:
    """执行一轮流式生成，实时展示文本并返回完整回答。"""

    chunks: list[str] = []

    print("助手：", end="", flush=True)

    try:
        # 复用外部传入的客户端，逐段接收模型回答
        async for text in client.chat_stream(messages):
            # 每收到一段文本就立即显示
            print(text, end="", flush=True)

            # 暂存文本片段，生成结束后再拼接
            chunks.append(text)

    finally:
        # 正常完成、请求异常或用户中断时都进行换行
        print()

    return "".join(chunks)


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
            answer = runner.run(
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

        except APIError as exc:
            # 模型请求失败，保留之前的完整对话
            print(
                f"模型调用失败：{type(exc).__name__}",
                file=sys.stderr,
            )
            continue

        if not answer.strip():
            print("模型未返回有效文本。", file=sys.stderr)
            continue

        history.append(user_message)
        history.append({
            "role": "assistant",
            "content": answer,
        })

    return 0