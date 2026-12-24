import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import ValidationError

from mini_agent.config.exceptions import ConfigError
from mini_agent.config.schemas import AppConfig, Settings


def load_config(config_path: Path) -> AppConfig:
    with config_path.open("r", encoding="utf-8") as file:
        #  把文件内容解析成 Python 字典，赋给变量 config
        config = yaml.safe_load(file)

    # 「用 AppConfig 的规则检查这个字典」：检查键名有没有拼错、类型对不对、timeout 是否大于 0。检查通过就返回一个 AppConfig 实例
    return AppConfig.model_validate(config)

def load_settings(project_root: Path) -> Settings:
    """加载环境变量和 YAML 配置，组装完整的运行时配置。"""

    env_path = project_root / ".env"
    config_path = project_root / "config.yaml"

    try:
        # 优先保留外部已经设置的环境变量
        load_dotenv(env_path, override=False)

        api_key = os.getenv("MINI_AGENT_API_KEY", "").strip()

        if not api_key:
            raise ConfigError("未设置 MINI_AGENT_API_KEY，请检查环境变量或 .env 文件。")

        # 复用已有的 YAML 配置加载逻辑
        config = load_config(config_path)

        return Settings(
            config=config,
            api_key=api_key,
        )

    except FileNotFoundError as exc:
        raise ConfigError("找不到 config.yaml 文件。") from exc

    except yaml.YAMLError as exc:
        raise ConfigError("请检查 config.yaml 的语法和缩进。") from exc

    except ValidationError as exc:
        # 汇总所有字段的校验错误，不输出原始配置值
        errors = []

        for error in exc.errors():
            field = ".".join(map(str, error["loc"])) or "根节点"
            message = error["msg"]
            errors.append(f"{field} - {message}")

        raise ConfigError("\n".join(errors)) from exc

    except UnicodeDecodeError as exc:
        raise ConfigError("请检查配置文件是否使用 UTF-8 编码。") from exc

    except OSError as exc:
        raise ConfigError(f"配置文件读取失败：{exc}") from exc