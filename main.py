import os
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from mini_agent.config.loader import load_config


# 我们约定返回 0 表示成功，返回 1 表示失败。
def main() -> int:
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

    model = config.llm.model
    base_url = config.llm.base_url
    timeout = config.llm.timeout

    print("API Key 已成功读取。")
    print(f"模型名称：{model}")
    print(f"接口地址：{base_url}")
    print(f"超时时间：{timeout} 秒")

    return 0


if __name__ == "__main__":
    # 配置加载成功 → return 0 → sys.exit(0) → 执行成功
    # 配置加载失败 → return 1 → sys.exit(1) → 执行失败
    sys.exit(main())