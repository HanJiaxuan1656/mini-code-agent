from dataclasses import replace
from pathlib import Path
from time import perf_counter

from rich import box
from rich.console import Console
from rich.status import Status
from rich.table import Table
from rich.text import Text

from mini_agent.agent.events import AgentEvents
from mini_agent.llm.usage import SessionUsage


def _brief(value: str, limit: int = 100) -> str:
    """把工具参数和错误压成一行，去掉控制字符。"""

    text = "".join(
        ch if ch.isprintable() else " "
        for ch in value
    )

    return text if len(text) <= limit else text[:limit] + "…"


def _tokens(
    before: SessionUsage,
    after: SessionUsage,
) -> str:
    """计算指定时间段内的 Token 消耗。"""

    total = after.total_tokens - before.total_tokens
    unknown = (
        after.unknown_usage_count
        - before.unknown_usage_count
    )

    if unknown:
        return f"已知 {total:,} Tokens（{unknown} 次请求用量未知）"

    return f"{total:,} Tokens"


def print_welcome(
    console: Console,
    *,
    model: str,
    workspace: Path | None,
    verbose: bool,
) -> None:
    """展示程序启动信息。"""

    console.print()
    console.print(
        "  Mini Coding Agent",
        style="bold cyan",
    )
    console.print()

    # 使用无边框表格，让各项信息自动对齐
    info = Table.grid(padding=(0, 2))

    info.add_column(style="dim")
    info.add_column()

    if workspace is not None:
        info.add_row("  工作区", Text(str(workspace)))

    info.add_row("  模型", Text(model))

    mode = "Agent · 只读" if workspace else "普通对话"

    info.add_row("  模式", mode)

    if verbose:
        info.add_row("  调试", Text("已开启", style="yellow"))

    console.print(info)

    console.print()

    console.print(
        "  /usage 查看用量    /exit 退出",
        style="dim",
    )


def print_session_usage(
    console: Console,
    stats: SessionUsage,
    turns: int,
    tools: int,
) -> None:
    """使用表格展示当前会话的累计用量。"""

    table = Table(
        title="会话统计",
        title_style="bold cyan",
        show_header=False,
        box=box.SIMPLE,
        padding=(0, 2),
    )

    # 第一列为统计项，第二列为右对齐的数值
    table.add_column(style="dim", min_width=12)
    table.add_column(justify="right", min_width=12)

    table.add_row("任务轮数", f"{turns:,}")
    table.add_row("模型请求", f"{stats.request_count:,} 次")
    table.add_row("自动重试", f"{stats.retry_count:,} 次")
    table.add_row("工具调用", f"{tools:,} 次")

    table.add_section()

    table.add_row("已知输入 Token", f"{stats.input_tokens:,}")
    table.add_row("已知输出 Token", f"{stats.output_tokens:,}")

    table.add_row(
        "已知总 Token",
        Text(f"{stats.total_tokens:,}", style="bold cyan"),
    )

    # 存在未知用量时单独提醒
    if stats.unknown_usage_count:
        table.add_row(
            "未知用量",
            Text(
                f"{stats.unknown_usage_count} 次",
                style="yellow",
            ),
        )

    table.add_section()

    table.add_row(
        "模型累计耗时",
        f"{stats.total_duration:.2f}s",
    )

    console.print()
    console.print(table)


class TurnDisplay(AgentEvents):
    """管理单轮 Agent 任务的终端展示。"""

    def __init__(
        self,
        console: Console,
        stats: SessionUsage,
        *,
        verbose: bool,
    ):
        self.console = console
        self.stats = stats
        self.verbose = verbose

        # 保存本轮开始时间和用量快照
        self.started_at = perf_counter()
        self.before_turn = replace(stats)
        self.before_step = self.before_turn

        self.step = 0
        self.tool_count = 0

        # 管理等待动画和当前步骤的文本输出状态
        self.status: Status | None = None
        self.has_text = False

    def on_step_started(self, step: int) -> None:
        """每次模型决策开始时展示等待动画。"""

        self.step = step
        self.before_step = replace(self.stats)

        # 在不同模型步骤之间增加间距
        self.console.print()

        if (
            self.console.is_terminal
            and not self.console.is_dumb_terminal
        ):
            self.status = self.console.status(
                Text("正在等待模型…", style="cyan"),
                spinner="dots",
                spinner_style="cyan",
            )

            self.status.start()

        elif step == 1:
            self.console.print(
                "正在等待模型…",
                style="dim",
            )

    def _stop_waiting(self) -> None:
        """停止并清除当前等待动画。"""

        if self.status is not None:
            self.status.stop()
            self.status = None

    def on_text(self, text: str) -> None:
        """实时展示模型返回的文本片段。"""

        if not self.has_text:
            self._stop_waiting()

            # 首个文本片段到达时打印回答前缀
            self.console.print(
                "● ",
                style="bold",
                end="",
            )

            self.has_text = True

        # 多行正文与第一行文字保持对齐
        # 只改变终端展示，不修改保存到 messages 中的内容
        display_text = text.replace("\n", "\n  ")

        # 保留原来的流式输出方式
        print(display_text, end="", flush=True)

    def close_step(self) -> None:
        """清理当前步骤的动画和文本展示状态。"""

        self._stop_waiting()

        if self.has_text:
            print()
            self.has_text = False

    def on_step_finished(
        self,
        finish_reason: str,
    ) -> None:
        """模型决策结束，详细模式下展示步骤统计。"""

        self.close_step()

        if not self.verbose:
            return

        before = self.before_step
        now = self.stats

        # 计算当前步骤的消耗
        input_tokens = now.input_tokens - before.input_tokens
        output_tokens = now.output_tokens - before.output_tokens
        retries = now.retry_count - before.retry_count

        self.console.print(
            f"  [步骤 {self.step}] "
            f"finish_reason={finish_reason} · "
            f"已知输入 {input_tokens:,} · "
            f"已知输出 {output_tokens:,} · "
            f"{_tokens(before, now)} · "
            f"重试 {retries} 次 · "
            f"{now.last_duration:.2f}s",
            style="dim",
            markup=False,
        )

    def on_tool_started(
            self,
            name: str,
            summary: str,
    ) -> None:
        """展示工具名称和工具提供的参数摘要。"""

        # 终端展示名称可以与实际工具名称不同
        label = "Read" if name == "read_file" else _brief(name)

        line = Text()

        line.append("● ", style="bold blue")
        line.append(label, style="bold")

        # 部分工具可能没有需要展示的参数
        if summary:
            line.append(f"({_brief(summary)})")

        self.console.print(line)

    def on_tool_finished(
            self,
            name: str,
            error: str | None,
    ) -> None:
        """展示工具执行结果。"""

        # 按返回结果的次数统计。参数校验失败也会产生一次结果，但可能没有开始通知。
        self.tool_count += 1

        if error is not None:
            self.console.print(
                f"  └─ {_brief(name)} 失败：{_brief(error)}",
                style="red",
                markup=False,
            )
        else:
            self.console.print(
                "  └─ 执行成功",
                style="green",
            )

    def print_summary(self) -> None:
        """展示整轮任务的最终统计。"""

        elapsed = perf_counter() - self.started_at

        parts = [f"{self.step} 步"]

        # 普通对话没有调用工具时省略这一项
        if self.tool_count:
            parts.append(f"{self.tool_count} 次工具调用")

        parts.append(_tokens(self.before_turn, self.stats))
        parts.append(f"{elapsed:.2f}s")

        # 使用较弱的颜色，减少统计信息对正文的干扰
        self.console.print()

        self.console.print(
            "  " + " · ".join(parts),
            style="dim",
        )
