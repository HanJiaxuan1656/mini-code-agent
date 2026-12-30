"""核对任务状态和本轮的实际执行记录，不从自然语言推断验证要求。"""
from dataclasses import dataclass

from mini_agent.agent.state import TurnState
from mini_agent.agent.todo import TodoItem, TodoStatus, VerificationRequirement
from mini_agent.agent.verification import VerificationState


@dataclass(frozen=True)
class CompletionCheck:
    pending: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    verification_issues: tuple[str, ...] = ()

    @property
    def satisfied(self) -> bool:
        return not self.pending and not self.blocked

    @property
    def should_continue(self) -> bool:
        return bool(self.pending)

    def reminder(self) -> str:
        # 只把程序生成的编号和原因放入提示，不拼入模型提供的任务正文。
        return (
            "本轮清单尚未完成。" + " ".join(self.pending[:10])
            + " 请核对清单并继续可执行的工作。尊重已有拒绝，不能继续时记录阻塞原因。"
            "不要重复创建任务或无依据地标记完成。"
        )

    def summary(self, state: TurnState) -> str:
        lines = ["本轮任务尚未全部完成。"]
        if state.verification.has_changes:
            lines.append("本轮有文件修改已写入。")
        # 只有本地汇报展示任务正文，临时系统提醒只引用编号。
        items = state.todos.list_items()
        if len(items) <= 10:
            for item in items:
                title = "".join(c if c.isprintable() else " " for c in item.content)
                lines.append(f"任务 {item.id} · {title}")
        for title, issues in (("待处理", self.pending), ("已阻塞", self.blocked)):
            if issues:
                lines.append(f"{title}（{len(issues)} 项）")
                lines.extend(f"- {reason}" for reason in issues[:10])
                if len(issues) > 10:
                    lines.append(f"另有 {len(issues) - 10} 项未列出。")
        return "\n".join(lines)


def _verification_issue(item: TodoItem, evidence: VerificationState) -> str | None:
    if item.verification == VerificationRequirement.NONE:
        return None
    if item.verification == VerificationRequirement.CHANGE_AND_TESTS and not evidence.has_changes:
        return "本轮尚无成功修改记录。"
    if evidence.is_verified:
        return None
    if evidence.last_test_version is None:
        return "本轮尚未运行测试。"
    if evidence.last_test_version != evidence.change_version:
        return "最近一次测试后又有修改，最新版本尚未验证。"
    return "当前版本的最近一次测试未通过。"


def check_completion(state: TurnState) -> CompletionCheck:
    pending: list[str] = []
    blocked: list[str] = []
    verification_issues: list[str] = []
    evidence = state.verification
    for item in state.todos.list_items():
        label = f"任务 {item.id}"
        if item.status == TodoStatus.BLOCKED:
            reason = "".join(c if c.isprintable() else " " for c in item.blocked_reason or "")
            blocked.append(f"{label} 已阻塞（{reason}）。")
        elif (
            item.verification != VerificationRequirement.NONE
            and evidence.test_declined and not evidence.is_verified
        ):
            blocked.append(f"{label} 未获测试执行授权，尚未验证通过。")
        elif item.status == TodoStatus.PENDING:
            pending.append(f"{label} 尚未开始。")
        elif item.status == TodoStatus.IN_PROGRESS:
            pending.append(f"{label} 仍在进行中。")
        elif issue := _verification_issue(item, evidence):
            message = f"{label} {issue}"
            pending.append(message)
            verification_issues.append(message)

    return CompletionCheck(tuple(pending), tuple(blocked), tuple(verification_issues))
