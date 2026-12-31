from dataclasses import dataclass

from mini_agent.execution.schemas import ExecutionResult


@dataclass
class VerificationState:
    """记录单轮任务中的文件修改和测试验证状态。"""

    # 每次成功修改文件后递增。
    change_version: int = 0

    # 最近一次有效的测试通过记录所对应的版本。
    verified_version: int | None = None

    # 表示最近一次测试的版本，该版本是否通过
    last_test_version: int | None = None
    last_test_passed: bool | None = None

    # 未获授权不等于测试失败，不覆盖上一份真实结果。
    test_declined: bool = False

    def record_change(self) -> None:
        """记录一次已经成功落盘的文件修改。"""

        self.change_version += 1

    def record_test(self, result: ExecutionResult) -> None:
        """根据执行器返回的真实结果记录测试状态。"""

        self.last_test_version = self.change_version
        self.last_test_passed = result.succeeded

        if result.succeeded:
            self.verified_version = self.change_version
        else:
            # 后续复测失败时，旧的通过记录不能继续作为依据。
            self.verified_version = None

    @property
    def has_changes(self) -> bool:
        """本轮是否发生过成功的文件修改。"""

        return self.change_version > 0

    @property
    def is_verified(self) -> bool:
        """当前版本是否具有有效的测试通过记录。"""

        return self.verified_version == self.change_version

    @property
    def test_status(self) -> str:
        """本轮只有一份测试证据，供清单验收和终端展示共用。"""
        if self.is_verified:
            return "当前版本测试通过。"
        if self.test_declined:
            return "未获测试执行授权，尚未验证通过。"
        if self.last_test_version is None:
            return "本轮尚未运行测试。"
        if self.last_test_version != self.change_version:
            return "最近一次测试后又有修改，最新版本尚未验证。"
        return "当前版本的最近一次测试未通过。"

    @property
    def needs_verification(self) -> bool:
        """本轮发生过修改，且最新版本尚未验证通过。"""

        return self.has_changes and not self.is_verified
