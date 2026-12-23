import asyncio
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from openai import APIError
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


    user_input = input("你：").strip()

    if not user_input:
        print("输入不能为空。", file=sys.stderr)
        return 1

    try:
        answer = await chat(
            config=config.llm,
            api_key=api_key,
            user_input=user_input,
        )
    except APIError as exc:
        print(f"模型调用失败：{type(exc).__name__}", file=sys.stderr)
        return 1

    if not answer.strip():
        print("模型未返回有效文本。", file=sys.stderr)
        return 1

    print(f"助手：{answer}")

    return 0


if __name__ == "__main__":
    # 配置加载成功 → return 0 → sys.exit(0) → 执行成功
    # 配置加载失败 → return 1 → sys.exit(1) → 执行失败
    sys.exit(asyncio.run(main()))