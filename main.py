import asyncio
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from openai import APIError
from openai.types.chat import ChatCompletionMessageParam
from pydantic import ValidationError

from mini_agent.config.loader import load_config
from mini_agent.config.schemas import LLMConfig
from mini_agent.llm.client import chat_stream
from mini_agent.llm.exceptions import IncompleteResponseError

# 异步函数，generate_answer(...) 返回协程对象，await generate_answer(...) 等这个协程执行完成后，拿到它 return 的值
async def generate_answer(
    config: LLMConfig,
    api_key: str,
    messages: list[ChatCompletionMessageParam],
) -> str:
    """执行一轮流式生成，实时展示文本并返回完整回答。"""

    chunks: list[str] = []

    print("助手：", end="", flush=True)

    try:
        async for text in chat_stream(
            config=config,
            api_key=api_key,
            messages=messages,
        ):
            # 每收到一段文本就立即显示
            print(text, end="", flush=True)

            # 暂存文本片段，生成结束后再拼接
            chunks.append(text)

    finally:
        # 正常完成、请求异常或用户中断时都进行换行
        print()

    return "".join(chunks)

# 我们约定返回 0 表示成功，返回 1 表示失败。
def main(runner: asyncio.Runner) -> int:
    load_dotenv(Path(__file__).with_name(".env"))

    api_key = os.getenv("MINI_AGENT_API_KEY", "").strip()

    if not api_key:
        print("未配置 API Key，请检查 .env 文件。", file=sys.stderr)
        return 1

    config_path = Path(__file__).with_name("config.yaml")
    try:
        config = load_config(config_path)

    except FileNotFoundError:
        print("配置错误：找不到 config.yaml", file=sys.stderr)
        return 1

    except yaml.YAMLError:
        print("配置错误：请检查 YAML 格式和缩进", file=sys.stderr)
        return 1

    except ValidationError as exc:
        for error in exc.errors():
            field = ".".join(map(str, error["loc"]))
            message = error["msg"]
            print(f"配置错误：{field} - {message}", file=sys.stderr)
        return 1

    except OSError as exc:
        print(f"配置文件读取失败：{exc}", file=sys.stderr)
        return 1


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
            # 每轮生成独立运行，复用同一个事件循环
            answer = runner.run(
                generate_answer(
                    config=config.llm,
                    api_key=api_key,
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


if __name__ == "__main__":
    # 配置加载成功 → return 0 → sys.exit(0) → 执行成功
    # 配置加载失败 → return 1 → sys.exit(1) → 执行失败
    # 整个会话共用一个事件循环，退出时统一释放资源
    with asyncio.Runner() as runner:
        exit_code = main(runner)

    sys.exit(exit_code)