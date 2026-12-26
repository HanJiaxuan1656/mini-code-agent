class AgentEvents:
    """Agent 提供的通知接口。调用方按需重写方法。"""

    def on_step_started(self, step: int) -> None:
        pass

    def on_text(self, text: str) -> None:
        pass

    def on_step_finished(self, finish_reason: str) -> None:
        pass

    def on_tool_started(self, name: str, path: str) -> None:
        pass

    def on_tool_finished(self, name: str, error: str | None) -> None:
        pass