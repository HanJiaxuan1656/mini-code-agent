"""核对任务状态和本轮的实际执行记录，不从自然语言推断验证要求。"""
from dataclasses import dataclass

from mini_agent.agent.state import TurnState
from mini_agent.agent.todo import TodoStatus, VerificationRequirement


@dataclass(frozen=True)
class CompletionCheck:
    """只记录本轮验收结论，不改变模型提交的 Todo 状态。"""

    pending: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    verification_issues: tuple[str, ...] = ()
    accepted_ids: tuple[int, ...] = ()
    test_status: str | None = None
    # 提示未纳入验收的测试结果，不强制修复只要求分析的失败。
    warnings: tuple[str, ...] = ()

    @property
    def satisfied(self) -> bool:
        """只判断清单声明的条件是否满足。"""
        return not self.should_continue and not self.blocked

    @property
    def can_report_success(self) -> bool:
        """有额外验证警告时，不直接宣布全部完成。"""
        return self.satisfied and not self.warnings

    @property
    def should_continue(self) -> bool:
        return bool(self.pending or self.verification_issues)

    @property
    def outcome(self) -> str:
        if self.satisfied:
            if not self.accepted_ids:
                return "无清单"
            return "全部完成" if self.can_report_success else "仅满足清单声明的条件"
        if not self.should_continue and self.accepted_ids:
            return "部分完成"
        return "尚未完成"

    @property
    def warning_text(self) -> str:
        return "验证提醒：" + " ".join(self.warnings) if self.warnings else ""

    def warning_reminder(self) -> str:
        return (
            self.warning_text
            + " 请核对用户原始需求。若要求测试通过，请补充 tests 或 change_and_tests 验证项，"
            "在已授权范围内继续，尊重已拒绝的操作。若只要求复现、分析或汇报，"
            "请如实说明结果，不要擅自修复或重复测试。不要宣称当前版本已通过测试。"
        )

    def reminder(self) -> str:
        # 只把程序生成的编号和原因放入提示，不拼入模型提供的任务正文。
        return (
            "本轮清单尚未完成。" + " ".join((*self.verification_issues, *self.pending)[:10])
            + " 请核对清单并继续可执行的工作。尊重已有拒绝，不能继续时标为 blocked 并说明原因。"
            "不要重复创建任务或无依据地标记完成。"
        )

    def summary(self, state: TurnState) -> str:
        lines = [f"本轮任务{self.outcome}。"]
        if state.verification.has_changes:
            lines.append("本轮有文件修改已写入。")
        if self.warnings:
            lines.append(self.warning_text)
        elif self.test_status and not self.verification_issues and not state.verification.test_declined:
            lines.append(f"验证状态：{self.test_status}")
        # 只有本地汇报展示任务正文，临时系统提醒只引用编号。
        items = state.todos.list_items()
        if len(items) <= 10:
            for item in items:
                title = "".join(c if c.isprintable() else " " for c in item.content)
                result = "已验收" if item.id in self.accepted_ids else "未验收"
                lines.append(f"任务 {item.id} · {result} · {title}")
        for title, issues in (
            ("待处理", self.pending),
            ("验证问题", self.verification_issues),
            ("已阻塞", self.blocked),
        ):
            if issues:
                lines.append(f"{title}（{len(issues)} 项）")
                lines.extend(f"- {reason}" for reason in issues[:10])
                if len(issues) > 10:
                    lines.append(f"另有 {len(issues) - 10} 项未列出。")
        return "\n".join(lines)


def check_completion(state: TurnState) -> CompletionCheck:
    pending: list[str] = []
    blocked: list[str] = []
    missing_changes: list[int] = []
    missing_tests: list[int] = []
    accepted: list[int] = []
    evidence = state.verification
    items = state.todos.list_items()
    for item in items:
        label = f"任务 {item.id}"
        needs_tests = item.verification != VerificationRequirement.NONE
        if item.status == TodoStatus.BLOCKED:
            reason = "".join(c if c.isprintable() else " " for c in item.blocked_reason or "")
            blocked.append(f"{label} 已阻塞（{reason}）。")
        elif needs_tests and evidence.test_declined and not evidence.is_verified:
            # 拒绝不会清除同一版本已经取得的通过记录，也不能触发再次审批。
            blocked.append(f"{label} {evidence.test_status}")
        elif item.status == TodoStatus.PENDING:
            pending.append(f"{label} 尚未开始。")
        elif item.status == TodoStatus.IN_PROGRESS:
            pending.append(f"{label} 仍在进行中。")
        elif item.verification == VerificationRequirement.CHANGE_AND_TESTS and not evidence.has_changes:
            missing_changes.append(item.id)
        elif needs_tests and not evidence.is_verified:
            missing_tests.append(item.id)
        else:
            accepted.append(item.id)

    # 按原因合并。清单可分批追加，提醒中也要限制每组展示的任务数。
    issues: list[str] = []
    for ids, reason in (
        (missing_changes, "本轮尚无成功修改记录。"),
        (missing_tests, evidence.test_status),
    ):
        if ids:
            affected = "、".join(map(str, ids[:10]))
            if len(ids) > 10:
                affected += f" 等 {len(ids)} 项"
            issues.append(f"任务 {affected} {reason}")
    requires_tests = any(item.verification != VerificationRequirement.NONE for item in items)
    warnings = ()
    if (
        not requires_tests
        and evidence.last_test_version == evidence.change_version
        and evidence.last_test_passed is False
    ):
        scope = "清单未声明测试通过要求。" if items else "本轮未创建任务清单。"
        if evidence.test_declined:
            scope += "复测未获授权。"
        warnings = (f"当前版本测试未通过。{scope}",)

    show_tests = evidence.last_test_version is not None or evidence.test_declined or requires_tests
    return CompletionCheck(
        pending=tuple(pending),
        blocked=tuple(blocked),
        verification_issues=tuple(issues),
        accepted_ids=tuple(accepted),
        test_status=evidence.test_status if show_tests else None,
        warnings=warnings,
    )
