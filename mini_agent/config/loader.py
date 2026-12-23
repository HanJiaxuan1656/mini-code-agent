from pathlib import Path

import yaml

from mini_agent.config.schemas import AppConfig


def load_config(config_path: Path) -> AppConfig:
    with config_path.open("r", encoding="utf-8") as file:
        #  把文件内容解析成 Python 字典，赋给变量 config
        config = yaml.safe_load(file)

    # 「用 AppConfig 的规则检查这个字典」：检查键名有没有拼错、类型对不对、timeout 是否大于 0。检查通过就返回一个 AppConfig 实例
    return AppConfig.model_validate(config)