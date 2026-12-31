from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
import sys

from rich import box
from rich.console import Console
from rich.status import Status
from rich.table import Table
from rich.text import Text

from mini_agent.agent.completion import CompletionCheck
from mini_agent.agent.events import AgentEvents
from mini_agent.agent.todo import TodoItem, TodoStatus
from mini_agent.changes.manager import FileChange
from mini_agent.cli.input import TerminalInput
from mini_agent.execution.schemas import ExecutionPlan, ExecutionResult, pytest_summary
from mini_agent.llm.usage import SessionUsage
from mini_agent.permissions.schemas import (
    PermissionRequest,
    PermissionResult,
    ReadScope,
)

# 新文件按正文大小判断，已有文件按本次 Diff 大小判断。
MAX_PREVIEW_LINES = 30
MAX_PREVIEW_BYTES = 4096

PREVIEW_EDGE_LINES = 5
PREVIEW_LINES_PER_SIGN = 3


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

    mode = "Agent · 写入需确认 · 本地测试逐次审批" if workspace else "普通对话"

    info.add_row("  模式", mode)

    if verbose:
        info.add_row("  调试", Text("已开启", style="yellow"))

    console.print(info)

    console.print()

    console.print("  Enter 提交 · Alt+Enter 换行 · /paste 多行模式（Ctrl+D 提交）", style="dim")
    commands = "  /usage 查看用量    /exit 退出"

    if workspace is not None:
        commands = "  /undo 撤销修改    " + commands.strip()

    console.print(
        commands,
        style="dim",
    )


@dataclass
class ToolStats:
    """串行工具调用的会话累计值，轮次统计取快照差值。"""

    finished: int = 0
    failed: int = 0
    elapsed: float = 0.0
    waiting: float = 0.0

    @property
    def execution(self) -> float:
        return max(0.0, self.elapsed - self.waiting)


def _cache_summary(before: SessionUsage, after: SessionUsage) -> str:
    requests = after.request_count - before.request_count
    missing = after.unknown_cache_count - before.unknown_cache_count
    hits = after.cached_tokens - before.cached_tokens
    if missing == requests:
        return "缓存命中未知"
    if missing:
        return f"已知缓存命中 {hits:,}（{missing} 次未知）"
    inputs = after.input_tokens - before.input_tokens
    return f"缓存命中 {hits:,}，未命中 {inputs - hits:,}"


def print_session_usage(
    console: Console,
    stats: SessionUsage,
    turns: int,
    tools: ToolStats,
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
    table.add_row("工具调用", f"{tools.finished:,} 次")
    table.add_row("工具成功 / 失败", f"{tools.finished - tools.failed} / {tools.failed}")

    table.add_section()

    table.add_row("已知输入 Token", f"{stats.input_tokens:,}")
    table.add_row("输入缓存", _cache_summary(SessionUsage(), stats))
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
    table.add_row("工具执行耗时", f"{tools.execution:.2f}s")
    table.add_row("审批等待耗时", f"{tools.waiting:.2f}s")
    console.print(table)


class TurnDisplay(AgentEvents):
    """管理单轮 Agent 任务的终端展示。"""

    def __init__(
        self,
        console: Console,
        stats: SessionUsage,
        *,
        verbose: bool,
        tools: ToolStats | None = None,
        terminal: TerminalInput | None = None,
    ):
        self.console = console
        self.stats = stats
        self.verbose = verbose

        # 保存本轮开始时间和用量快照
        self.started_at = perf_counter()
        self.before_turn = replace(stats)
        self.before_step = self.before_turn

        self.step = 0
        self.terminal = terminal or TerminalInput(console)
        self.tools = tools if tools is not None else ToolStats()
        self.before_tools = replace(self.tools)
        self.step_tools = self.before_tools

        # 管理等待动画和当前步骤的文本输出状态
        self.status: Status | None = None
        self.has_text = False

    @property
    def tool_count(self) -> int:
        return self.tools.finished - self.before_tools.finished

    def on_step_started(self, step: int, max_steps: int) -> None:
        """每次模型决策开始时展示等待动画。"""

        self.step = step
        self.before_step = replace(self.stats)
        self.step_tools = replace(self.tools)

        self.console.print()
        if self.verbose:
            self.console.rule(Text(f"步骤 {step}/{max_steps}", style="bold cyan"),
                              align="left", style="dim cyan")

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

    def on_model_finished(self) -> None:
        # 工具审批前先停止动画，并结束流式文本行。
        self.close_step()

    def on_step_finished(self, finish_reason: str) -> None:
        """工具和清单展示完毕后，按本步快照计算增量。"""

        self.close_step()
        if not self.verbose:
            return

        before, now = self.before_step, self.stats
        tokens = _tokens(before, now)
        if now.request_count - before.request_count > now.unknown_usage_count - before.unknown_usage_count:
            tokens += (f"（输入 {now.input_tokens - before.input_tokens:,} · "
                       f"输出 {now.output_tokens - before.output_tokens:,}）")

        parts = [tokens, f"模型 {now.total_duration - before.total_duration:.2f}s"]
        count = self.tools.finished - self.step_tools.finished
        failed = self.tools.failed - self.step_tools.failed
        if count:
            parts.append(f"工具 {count - failed}/{count}")
        if failed:
            parts.append(f"失败 {failed} 次")

        waiting = self.tools.waiting - self.step_tools.waiting
        if waiting >= 0.01:
            parts.append(f"审批等待 {waiting:.2f}s")
        retries = now.retry_count - before.retry_count
        if retries:
            parts.append(f"重试 {retries} 次")
        if finish_reason not in {"stop", "tool_calls"}:
            parts.append({"interrupted": "已中断", "error": "异常结束"}.get(
                finish_reason, f"finish_reason={_brief(finish_reason)}",
            ))

        warning = failed or finish_reason not in {"stop", "tool_calls"}
        self.console.print(Text("  " + " · ".join(parts), style="yellow" if warning else "dim"))

    def _confirm_new_file_preview(
        self,
        change: FileChange,
    ) -> bool | None:
        """展示大型新建文件的折叠预览。

        True 表示同意创建，False 表示拒绝，
        None 表示继续展示完整 Diff。
        """

        content = change.after.content
        lines = content.decode("utf-8").splitlines()

        if (
            len(lines) <= MAX_PREVIEW_LINES
            and len(content) <= MAX_PREVIEW_BYTES
        ):
            return None

        self.console.print()
        self.console.print(
            f"  文件大小：{len(content) / 1024:.1f} KiB"
        )
        self.console.print(
            f"  文件行数：{len(lines)} 行"
        )

        self.console.print()
        self.console.print(
            "  内容预览（已折叠）",
            style="bold cyan",
        )

        edge = PREVIEW_EDGE_LINES

        # 文件行数较少但单行很长时，只截断每行的展示内容。
        if len(lines) <= edge * 2:
            preview = lines
        else:
            preview = lines[:edge] + lines[-edge:]

        for index, line in enumerate(preview):
            if index == edge and len(lines) > edge * 2:
                hidden = len(lines) - edge * 2

                self.console.print(
                    f"  ··· 已折叠 {hidden} 行 ···",
                    style="dim",
                )

            self.console.print(
                Text(f"+ {_brief(line, limit=120)}", style="green"),
            )

        return self._ask_folded_change("创建完整文件")

    def _confirm_diff_preview(self, diff: str) -> bool | None:
        """大范围修改只节选首尾区块，统计仍覆盖完整差异。"""
        if (
            diff.count("\n") <= MAX_PREVIEW_LINES
            and len(diff.encode("utf-8")) <= MAX_PREVIEW_BYTES
        ):
            return None

        # 跳过两行文件头。正文中也可能出现以 +++ 或 --- 开头的变更行。
        lines = diff.removesuffix("\n").split("\n")
        added = removed = 0
        hunks = []
        for index in range(2, len(lines)):
            line = lines[index]
            if line.startswith("@@ "):
                hunks.append(index)
            elif line.startswith("+"):
                added += 1
            elif line.startswith("-"):
                removed += 1

        if not hunks:
            return None

        self.console.print()
        self.console.print(Text.assemble(
            (f"  +{added} 行", "green"),
            (f"   -{removed} 行", "red"),
            (f"   {len(hunks)} 个修改区块", "bold"),
        ))
        self.console.print("  修改预览（已折叠，仅节选变更行）", style="bold cyan")

        sections = (0, len(hunks) - 1) if len(hunks) > 1 else (0,)
        for section in sections:
            if section and len(hunks) > 2:
                self.console.print(f"  ··· 省略中间 {len(hunks) - 2} 个区块 ···", style="dim")
            start = hunks[section]
            end = hunks[section + 1] if section + 1 < len(hunks) else len(lines)
            self.console.print(Text(_brief(lines[start]), style="cyan"))

            # 分开限制增删行数，避免整段替换时预览里只有删除行。
            remaining = {"+": PREVIEW_LINES_PER_SIGN, "-": PREVIEW_LINES_PER_SIGN}
            for index in range(start + 1, end):
                line = lines[index]
                sign = line[:1]
                if remaining.get(sign, 0) > 0:
                    self._print_diff_line(line, folded=True)
                    remaining[sign] -= 1

        return self._ask_folded_change("应用全部修改")

    def _approval_input(self, extra: str = "") -> str:
        # 只计入阻塞等待审批输入的时间，查看完整 Diff 后的再次确认也累计。
        started = perf_counter()
        try:
            return self.terminal.read_approval(extra).strip().lower()
        finally:
            self.tools.waiting += perf_counter() - started

    def _ask_folded_change(self, action: str) -> bool | None:
        """只有显式选择 v 才展开，并重新询问是否写入。"""
        self.console.print()
        self.console.print(
            f"  当前仅展示部分内容，确认后将{action}。",
            style="yellow",
        )

        self.console.print(
            f"  [y] {action}  [v] 查看完整 Diff  [n] 拒绝",
            markup=False,
        )

        self.console.print(
            "  请选择 [y/v/N]：",
            style="bold yellow",
            markup=False,
        )

        try:
            answer = self._approval_input("v")

        except EOFError:
            self.console.print()
            return False

        if answer == "v":
            return None

        return answer in {"y", "yes"}

    def _print_diff_line(
        self, line: str, *, header: bool = False, folded: bool = False,
    ) -> None:
        if header:
            style = "bold"
        elif line.startswith("@@"):
            style = "cyan"
        elif line.startswith("+"):
            style = "green"
        elif line.startswith("-"):
            style = "red"
        else:
            style = "dim"

        # 完整视图和折叠视图都要避免终端执行文件中的控制字符。
        if folded:
            line = line[:121]
        visible = "".join(
            char if char.isprintable() or char == "\t" else repr(char)[1:-1]
            for char in line.removesuffix("\r")
        )
        if folded:
            visible = _brief(visible.expandtabs(4), limit=min(120, self.console.width - 1))
        self.console.print(Text(visible, style=style), soft_wrap=not folded)

    def _ask_read_scope(self) -> ReadScope | None:
        """单文件读取与批量搜索共用同一组授权选项。"""
        self.console.print()
        self.console.print(
            "  选择 t 或 s 后，后续工具也可读取所列路径的完整内容，包括更新后的内容。",
            style="yellow",
        )
        self.console.print(
            "  [y] 仅本次    [t] 本轮任务    [s] 本次会话    [n] 拒绝",
            markup=False,
        )
        self.console.print(
            "  请选择 [y/t/s/N]：", style="bold yellow", markup=False,
        )
        try:
            answer = self._approval_input("ts")
        except EOFError:
            self.console.print()
            return None

        return {
            "y": ReadScope.ONCE,
            "yes": ReadScope.ONCE,
            "t": ReadScope.TASK,
            "s": ReadScope.SESSION,
        }.get(answer)

    def confirm_permission(
        self,
        request: PermissionRequest,
        result: PermissionResult,
    ) -> ReadScope | None:
        """展示申请读取的路径与实际目标。"""
        self._stop_waiting()
        if not sys.stdin.isatty() or not self.console.is_terminal:
            return None

        self.console.print()
        self.console.print("  ⚠ 需要读取授权", style="bold yellow")
        self.console.print(f"  请求路径：{request.path!r}", markup=False)
        self.console.print(f"  实际目标：{str(result.target)!r}", markup=False)
        self.console.print(f"  申请原因：{result.reason}", markup=False)
        return self._ask_read_scope()

    def confirm_file_change(
        self,
        change: FileChange,
    ) -> bool:
        """展示文件修改差异，并获取用户的明确确认。"""

        self._stop_waiting()

        # 无法进行交互或展示预览时，默认拒绝写入。
        if not sys.stdin.isatty() or not self.console.is_terminal:
            return False

        operation = "修改文件" if change.before.existed else "创建文件"

        self.console.print()
        self.console.print(
            f"  ⚠ {operation}",
            style="bold yellow",
        )

        self.console.print(
            f"  请求路径：{change.request_path!r}",
            markup=False,
        )

        self.console.print(
            f"  实际目标：{str(change.before.path)!r}",
            markup=False,
        )

        if change.missing_dirs:
            base = change.missing_dirs[0].parent
            self.console.print(Text(f"  将同时创建以下目录（相对 {str(base)!r}）", style="yellow"))
            for path in change.missing_dirs:
                self.console.print(Text(f"    + {path.relative_to(base).as_posix()!r}"))

        if change.before.existed:
            decision = self._confirm_diff_preview(change.diff)
        else:
            decision = self._confirm_new_file_preview(change)

        if decision is not None:
            return decision

        self.console.print()
        self.console.print(
            "  修改预览",
            style="bold cyan",
        )

        for index, line in enumerate(change.diff.removesuffix("\n").split("\n")):
            self._print_diff_line(line, header=index < 2)

        self.console.print()
        self.console.print(
            "  是否应用以上修改？[y/N] ",
            style="bold yellow",
            markup=False,
        )

        try:
            answer = self._approval_input()

        except EOFError:
            self.console.print()
            return False

        return answer in {"y", "yes"}

    def confirm_batch_read(
        self,
        *,
        pattern: str,
        targets: tuple[Path, ...],
    ) -> ReadScope | None:
        """展示批量读取申请，并获取授权范围。"""

        self._stop_waiting()

        if not targets or not sys.stdin.isatty() or not self.console.is_terminal:
            return None

        self.console.print()
        self.console.print(
            "  ⚠ 搜索操作需要批量授权",
            style="bold yellow",
        )

        self.console.print(
            f"  搜索关键词：{pattern!r}",
            markup=False,
        )

        self.console.print(
            f"  以下 {len(targets)} 个文件需要额外授权："
        )

        for index, target in enumerate(targets, start=1):
            self.console.print(
                f"    {index}. {str(target)!r}",
                markup=False,
            )

        self.console.print(
            "  匹配到的内容将发送给模型服务。",
            style="yellow",
        )

        return self._ask_read_scope()

    def confirm_execution(self, plan: ExecutionPlan) -> bool:
        """执行授权独立于读写授权，不提供长期放行选项。"""
        self._stop_waiting()
        if not sys.stdin.isatty() or not self.console.is_terminal:
            return False

        self.console.print()
        self.console.print("  ⚠ 在本机运行 pytest", style="bold yellow")
        command = " ".join(plan.argv[1:])
        self.console.print(Text(f"  工作目录：{str(plan.cwd)!r}"), soft_wrap=True)
        self.console.print(Text(f"  命令：{plan.argv[0]!r} {command}"), soft_wrap=True)
        self.console.print(f"  超时：{plan.timeout:g} 秒")
        self.console.print(
            "  仅在可信项目中运行。测试没有沙箱隔离，可以访问工作区外的文件。\n"
            "  测试输出将发送给模型服务。/undo 无法撤销测试造成的更改。",
            style="yellow",
        )
        self.console.print(
            "  允许本次执行？[y/N] ", style="bold yellow", markup=False,
        )
        try:
            return self._approval_input() in {"y", "yes"}
        except EOFError:
            self.console.print()
            return False

    def on_execution_finished(self, result: ExecutionResult) -> None:
        summary = pytest_summary(result)
        if result.stdout_truncated or result.stderr_truncated:
            summary += " · 输出已截断"
        self.console.print(
            f"  └─ {summary}", style="green" if result.succeeded else "yellow",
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

    def on_tool_duration(self, seconds: float) -> None:
        self.tools.elapsed += seconds

    def on_tool_finished(
            self,
            name: str,
            error: str | None,
    ) -> None:
        """展示工具执行结果。"""

        # 按返回结果的次数统计。参数校验失败也会产生一次结果，但可能没有开始通知。
        self.tools.finished += 1

        if error is not None:
            self.tools.failed += 1
            self.console.print(
                f"  └─ {_brief(name)} 失败：{_brief(error)}",
                style="red",
                markup=False,
            )
        elif name != "run_tests":
            self.console.print(
                "  └─ 执行成功",
                style="green",
            )

    def on_todo_progress(
        self, items: tuple[TodoItem, ...], check: CompletionCheck,
    ) -> None:
        # 进度按清单本身计数；撤销测试证据不等于撤销已经做过的工作。
        counts = Counter(item.status for item in items)
        success = check.can_report_success
        self.console.print(
            f"  任务进度 {counts[TodoStatus.COMPLETED]}/{len(items)} · 待处理 {counts[TodoStatus.PENDING]}"
            f" · 进行中 {counts[TodoStatus.IN_PROGRESS]} · 已阻塞 {counts[TodoStatus.BLOCKED]}",
            style="green" if success else "cyan",
        )
        if check.warnings:
            self.console.print(Text(f"  {check.warning_text}", style="yellow"))
        elif check.test_status:
            detail = " ".join(check.verification_issues) or check.test_status
            self.console.print(Text(f"  验证状态 {detail}"))
        if not check.should_continue:
            verdict = f"  清单验收 {check.outcome}"
            if not (check.warnings and check.satisfied):
                verdict += f" · 已验收 {len(check.accepted_ids)}/{len(items)}"
            self.console.print(
                verdict, style="green" if success else "yellow",
            )
        labels = {
            TodoStatus.PENDING: "待处理",
            TodoStatus.IN_PROGRESS: "进行中",
            TodoStatus.COMPLETED: "已勾选",
            TodoStatus.BLOCKED: "已阻塞",
        }
        visible = items if self.verbose else items[:5]
        for item in visible:
            self.console.print(Text(f"    #{item.id} {labels[item.status]}  {_brief(item.content)}"))
        if len(items) > len(visible):
            self.console.print(f"    另有 {len(items) - len(visible)} 项", style="dim")
        for issue in check.blocked if self.verbose else check.blocked[:3]:
            self.console.print(Text(f"    {_brief(issue)}", style="yellow"))

    def on_completion_reminder(self) -> None:
        self.console.print("  清单或验证尚未完成，正在提醒模型核对。", style="yellow")

    def print_summary(self) -> None:
        """展示整轮任务的最终统计。"""

        elapsed = perf_counter() - self.started_at

        parts = [f"{self.step} 步"]

        # 普通对话没有调用工具时省略这一项
        count = self.tool_count
        failed = self.tools.failed - self.before_tools.failed
        if count:
            parts.append(f"{count} 次工具调用")

        parts.append(_tokens(self.before_turn, self.stats))
        if count:
            parts.append(f"工具成功 {count - failed}，失败 {failed}")
        parts.append(f"总耗时 {elapsed:.2f}s")

        # 使用较弱的颜色，减少统计信息对正文的干扰
        self.console.print()

        self.console.print(
            "  " + " · ".join(parts),
            style="dim",
        )

        before, now = self.before_turn, self.stats
        self.console.print(
            f"  已知输入 {now.input_tokens - before.input_tokens:,} · "
            f"输出 {now.output_tokens - before.output_tokens:,} · "
            f"{_cache_summary(before, now)} · 重试 {now.retry_count - before.retry_count} 次",
            style="dim",
        )
        self.console.print(
            f"  模型 {now.total_duration - before.total_duration:.2f}s · "
            f"工具执行 {self.tools.execution - self.before_tools.execution:.2f}s · "
            f"审批等待 {self.tools.waiting - self.before_tools.waiting:.2f}s",
            style="dim",
        )
