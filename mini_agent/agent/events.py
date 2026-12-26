class AgentEvents:
    """Agent 提供的通知接口。调用方按需重写方法。"""

    def on_step_started(self, step: int) -> None:
        pass

    def on_text(self, text: str) -> None:
        pass

    def on_step_finished(self, finish_reason: str) -> None:
        pass

    def on_tool_started(
        self,
        name: str,
        summary: str,
    ) -> None:
        """通知调用方工具即将执行，并提供参数摘要。"""

        pass

    def on_tool_finished(self, name: str, error: str | None) -> None:
        # error 为 None 表示成功。参数校验失败时，调用方可能只收到这一条失败通知。
        pass
