import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


DEFAULT_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class ExecutionPlan:
    """保存等待用户确认的执行计划。"""

    argv: tuple[str, ...]
    cwd: Path
    timeout: float = DEFAULT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class ExecutionResult:
    """保存一次子进程执行的结果。"""

    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_seconds: float

    # 分别记录两个输出流是否发生截断。
    stdout_truncated: bool = False
    stderr_truncated: bool = False

    @property
    def succeeded(self) -> bool:
        """判断命令是否正常结束并返回成功状态。"""

        return not self.timed_out and self.returncode == 0


class Executor(Protocol):
    """执行端接收已经审批的计划，返回实际运行结果。"""

    async def run(self, plan: ExecutionPlan) -> ExecutionResult: ...


def pytest_summary(result: ExecutionResult) -> str:
    """供终端和工具消息共用，避免把进程正常退出误报为测试通过。"""
    if result.timed_out:
        status = "测试超时"
    else:
        status = {
            0: "测试通过",
            1: "测试失败",
            2: "测试中断或收集出错",
            3: "pytest 内部错误",
            4: "pytest 启动或参数错误",
            5: "未收集到测试",
        }.get(result.returncode, "测试异常结束")
    code = result.returncode if result.returncode is not None else "无"
    summary = f"{status} · 退出码 {code} · {result.elapsed_seconds:.2f}s"

    # 只展示 pytest 最后一行明确报告的计数，不按进度点猜测，也不据此判断成败。
    if not result.timed_out and result.stdout.strip():
        last = result.stdout.rstrip().splitlines()[-1].strip(" =")
        count = r"\d+ (?:passed|failed|skipped|errors?|xfailed|xpassed|deselected|warnings?)"
        match = re.fullmatch(rf"({count}(?:, {count})*) in \d+(?:\.\d+)?s", last)
        if match:
            summary += f" · pytest 报告 {match[1]}"
    return summary


def build_test_plan(workspace: Path) -> ExecutionPlan:
    """构造固定的 pytest 执行计划。"""

    # 命令由程序生成，模型不能自行拼接 Shell 命令。
    argv = (
        sys.executable,
        "-m",
        "pytest",
        # -q 会叠加项目 addopts 中的 -q 并隐藏计数。直接指定同等的绝对级别。
        "--verbosity=-1",
        "--tb=short",
        ".",
    )

    return ExecutionPlan(
        argv=argv,
        cwd=workspace,
    )
