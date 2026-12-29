import asyncio
import os
from time import perf_counter

from mini_agent.execution.output import OutputBuffer
from mini_agent.execution.schemas import (
    ExecutionPlan,
    ExecutionResult,
)
from mini_agent.tools.exceptions import ToolExecutionError


CLEANUP_TIMEOUT_SECONDS = 3.0


def _build_environment() -> dict[str, str]:
    """为测试进程构造受限的环境变量。"""

    allowed = (
        "PATH",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "LANG",
        "LC_ALL",
    )

    env = {
        key: os.environ[key]
        for key in allowed
        if key in os.environ
    }

    # 统一 Python 输出编码，尽量及时获得子进程输出。
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    return env


class _ProcessProtocol(asyncio.SubprocessProtocol):
    """接收子进程输出，并在通信结束时通知执行器。"""

    def __init__(self) -> None:
        self.stdout = OutputBuffer()
        self.stderr = OutputBuffer()

        self.finished = asyncio.Event()
        self.error: Exception | None = None

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        """stdout 和 stderr 分别使用独立的输出缓冲区。"""

        if fd == 1:
            self.stdout.append(data)

        elif fd == 2:
            self.stderr.append(data)

    def pipe_connection_lost(
        self,
        fd: int,
        exc: Exception | None,
    ) -> None:
        if exc is not None:
            self.error = exc

    def connection_lost(self, exc: Exception | None) -> None:
        # 子进程退出后可能还有剩余输出，等通信结束再通知调用方。
        if exc is not None:
            self.error = exc

        self.finished.set()


class LocalExecutor:
    """在本地工作区执行已经经过审批的命令。"""

    async def run(
        self,
        plan: ExecutionPlan,
    ) -> ExecutionResult:

        loop = asyncio.get_running_loop()
        protocol = _ProcessProtocol()

        started = perf_counter()
        timed_out = False

        try:
            transport, _ = await loop.subprocess_exec(
                lambda: protocol,
                *plan.argv,
                cwd=plan.cwd,
                env=_build_environment(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

        except OSError as exc:
            raise ToolExecutionError(
                f"无法启动测试进程：{type(exc).__name__}"
            ) from exc

        try:
            try:
                async with asyncio.timeout(plan.timeout):
                    await protocol.finished.wait()

            except TimeoutError:
                timed_out = True

        finally:
            # 正常结束、超时或任务被取消时都需要释放进程资源。
            if transport.get_returncode() is None:
                try:
                    transport.kill()
                except ProcessLookupError:
                    pass

            transport.close()

            if not protocol.finished.is_set():
                try:
                    async with asyncio.timeout(CLEANUP_TIMEOUT_SECONDS):
                        await protocol.finished.wait()

                except TimeoutError as exc:
                    raise ToolExecutionError(
                        "测试进程清理超时。"
                    ) from exc

        if protocol.error is not None and not timed_out:
            raise ToolExecutionError(
                f"读取测试输出失败：{type(protocol.error).__name__}"
            )

        return ExecutionResult(
            returncode=None if timed_out else transport.get_returncode(),
            stdout=protocol.stdout.text(),
            stderr=protocol.stderr.text(),
            timed_out=timed_out,
            elapsed_seconds=perf_counter() - started,
            stdout_truncated=protocol.stdout.truncated,
            stderr_truncated=protocol.stderr.truncated,
        )