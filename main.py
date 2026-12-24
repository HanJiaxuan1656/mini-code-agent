import asyncio
import sys
from pathlib import Path

from mini_agent.cli.app import run_cli
from mini_agent.config.exceptions import ConfigError
from mini_agent.config.loader import load_settings
from mini_agent.llm.client import LLMClient



# 我们约定返回 0 表示成功，返回 1 表示失败。
def main(runner: asyncio.Runner) -> int:
    # 使用程序入口所在目录定位项目配置
    project_root = Path(__file__).resolve().parent

    try:
        settings = load_settings(project_root)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 1

    # 仅在创建模型客户端时提取原始密钥
    client = LLMClient(
        config=settings.config.llm,
        api_key=settings.api_key.get_secret_value(),
    )

    try:
        # 将已经初始化的客户端注入 CLI
        return run_cli(
            runner=runner,
            client=client,
        )
    finally:
        # 无论正常退出还是异常退出，都尝试释放客户端资源
        runner.run(client.close())




if __name__ == "__main__":
    # 配置加载成功 → return 0 → sys.exit(0) → 执行成功
    # 配置加载失败 → return 1 → sys.exit(1) → 执行失败
    # 整个会话共用一个事件循环，退出时统一释放资源
    with asyncio.Runner() as runner:
        exit_code = main(runner)

    sys.exit(exit_code)