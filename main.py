import argparse
import asyncio
import sys
from pathlib import Path

from mini_agent.cli.app import run_cli
from mini_agent.config.exceptions import ConfigError
from mini_agent.config.loader import load_settings
from mini_agent.llm.client import LLMClient


def parse_args() -> tuple[Path | None, bool]:
    """解析工作区和详细输出开关。"""

    parser = argparse.ArgumentParser(
        description="Mini Coding Agent",
    )

    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="允许 Agent 操作的工作区目录",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示步骤编号、用量、模型耗时及工具成功数，按需显示重试与审批等待",
    )

    args = parser.parse_args()

    # 没有指定工作区时，保留普通对话模式
    if args.workspace is None:
        return None, args.verbose

    try:
        # 将用户输入的路径转换为真实的绝对路径
        workspace = args.workspace.expanduser().resolve(
            strict=True,
        )

    except (OSError, RuntimeError) as exc:
        parser.error(f"无法访问工作区：{exc}")

    if not workspace.is_dir():
        parser.error("工作区必须是一个目录。")

    return workspace, args.verbose

# 我们约定返回 0 表示成功，返回 1 表示失败。
def main(runner: asyncio.Runner) -> int:

    # 解析用户希望 Agent 操作的工作区
    workspace, verbose = parse_args()

    # Agent 自身的配置始终从项目根目录加载
    project_root = Path(__file__).resolve().parent

    try:
        settings = load_settings(project_root)

    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 1

    client = LLMClient(
        config=settings.config.llm,
        api_key=settings.api_key.get_secret_value(),
    )

    try:
        # 将模型客户端和工作区一起传入 CLI
        return run_cli(
            runner=runner,
            client=client,
            workspace=workspace,
            verbose=verbose,
        )

    finally:
        runner.run(client.close())




if __name__ == "__main__":
    # 配置加载成功 → return 0 → sys.exit(0) → 执行成功
    # 配置加载失败 → return 1 → sys.exit(1) → 执行失败
    # 整个会话共用一个事件循环，退出时统一释放资源
    try:
        with asyncio.Runner() as runner:
            exit_code = main(runner)
    except KeyboardInterrupt:
        # 二次中断可能落在退出提示或客户端清理阶段。
        exit_code = 130

    sys.exit(exit_code)
