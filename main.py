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
from mini_agent.llm.client import chat


# 我们约定返回 0 表示成功，返回 1 表示失败。
async def main() -> int:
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
        user_input = input("\n你：").strip()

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
            answer = await chat(
                config=config.llm,
                api_key=api_key,
                messages=messages,
            )
        except APIError as exc:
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

        print(f"助手：{answer}")

    return 0


if __name__ == "__main__":
    # 配置加载成功 → return 0 → sys.exit(0) → 执行成功
    # 配置加载失败 → return 1 → sys.exit(1) → 执行失败
    sys.exit(asyncio.run(main()))