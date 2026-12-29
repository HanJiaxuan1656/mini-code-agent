"""S17 在临时工作区运行真实子进程，不请求模型服务。"""
import asyncio
import sys
from dataclasses import replace
from unittest.mock import patch

import pytest

from mini_agent.execution.local import LocalExecutor
from mini_agent.execution.output import MAX_OUTPUT_BYTES, OutputBuffer
from mini_agent.execution.schemas import ExecutionPlan, build_test_plan
from mini_agent.tools.exceptions import ToolExecutionError


@pytest.mark.parametrize("extra", [0, 1, 20000])
def test_output_boundary_and_chunks(extra):
    buffer = OutputBuffer()
    data = b"start" + b"x" * (MAX_OUTPUT_BYTES + extra - 8) + b"end"
    for pos in range(0, len(data), 137):
        buffer.append(data[pos:pos + 137])
    assert buffer.truncated == (extra > 0)
    if extra:
        assert f"已省略 {extra} 字节" in buffer.text()
        assert buffer.text().startswith("start") and buffer.text().endswith("end")
    else:
        assert buffer.text() == data.decode()


def test_real_process_drains_both_streams_and_filters_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MINI_AGENT_API_KEY", "FAKE_KEY")
    monkeypatch.setenv("PYTEST_ADDOPTS", "--bad-option")
    script = """
import os, sys
assert not {'MINI_AGENT_API_KEY', 'PYTEST_ADDOPTS'} & os.environ.keys()
assert sys.stdin.read() == ''
for stream in (sys.stdout, sys.stderr):
    stream.write('开头' + '中' * 200000 + '末尾')
"""
    plan = ExecutionPlan((sys.executable, "-c", script), tmp_path, timeout=10)
    result = asyncio.run(LocalExecutor().run(plan))
    assert result.succeeded and result.stdout_truncated and result.stderr_truncated
    for text in (result.stdout, result.stderr):
        assert text.startswith("开头") and text.endswith("末尾")
        assert "已省略" in text and len(text) < MAX_OUTPUT_BYTES


def test_no_tests_is_not_a_pass(tmp_path):
    result = asyncio.run(LocalExecutor().run(build_test_plan(tmp_path)))
    assert result.returncode == 5 and not result.succeeded


def test_process_start_failure(tmp_path):
    plan = replace(build_test_plan(tmp_path), cwd=tmp_path / "missing")
    with pytest.raises(ToolExecutionError, match="无法启动"):
        asyncio.run(LocalExecutor().run(plan))


@pytest.mark.parametrize("cancel", [True, False])
def test_cancel_and_timeout_stop_direct_child(tmp_path, cancel):
    # 让子进程报告启动状态，避免只测到尚未调度时的取消。
    script = """
import time
from pathlib import Path
print("started", flush=True)
Path("ready").touch()
time.sleep(20)
"""
    plan = ExecutionPlan((sys.executable, "-c", script), tmp_path, timeout=5 if cancel else 1)

    async def run():
        loop = asyncio.get_running_loop()
        start = loop.subprocess_exec
        transports = []

        async def record(*args, **kwargs):
            transport, protocol = await start(*args, **kwargs)
            transports.append(transport)
            return transport, protocol

        with patch.object(loop, "subprocess_exec", record):
            task = asyncio.create_task(LocalExecutor().run(plan))
            if cancel:
                async with asyncio.timeout(4):
                    while not (tmp_path / "ready").exists():
                        await asyncio.sleep(0.01)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                result = await task
                assert result.timed_out and result.returncode is None
                assert "started" in result.stdout and not result.succeeded
            assert transports[0].get_returncode() is not None

    asyncio.run(run())
