from dataclasses import dataclass, field

from openai.types.chat import ChatCompletionMessageToolCallUnion
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall

from mini_agent.llm.exceptions import IncompleteResponseError
from mini_agent.llm.schemas import ToolCall


def parse_tool_calls(
    tool_calls: list[ChatCompletionMessageToolCallUnion] | None,
) -> tuple[ToolCall, ...]:
    """将非流式响应中的工具调用转换为项目内部数据结构。"""

    if not tool_calls:
        return ()

    calls: list[ToolCall] = []

    for call in tool_calls:
        # 当前只支持 function 类型的工具
        if call.type != "function":
            raise IncompleteResponseError("暂不支持该工具调用类型。")

        if not call.id or not call.function.name:
            raise IncompleteResponseError("工具调用缺少 ID 或工具名称。")

        calls.append(
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments,
            )
        )

    return tuple(calls)


@dataclass
class _ToolCallBuffer:
    """保存一次尚未接收完成的流式工具调用。"""

    id: str = ""
    name: str = ""

    # 每个工具调用拥有独立的参数片段列表
    arguments: list[str] = field(default_factory=list)


class ToolCallAccumulator:
    """按 index 收集流式工具调用片段。"""

    def __init__(self) -> None:
        # index -> 对应工具调用的临时数据
        self._buffers: dict[int, _ToolCallBuffer] = {}

    def add(self, delta: ChoiceDeltaToolCall) -> None:
        """接收一个工具调用增量片段。"""

        # 第一次遇到该 index 时创建缓冲区
        buffer = self._buffers.setdefault(
            delta.index,
            _ToolCallBuffer(),
        )

        # ID 通常只在第一个数据块中出现
        if delta.id:
            buffer.id = delta.id

        # 部分数据块可能没有 function 信息
        if delta.function is None:
            return

        if delta.function.name:
            buffer.name = delta.function.name

        # 参数可能分多次返回，需要按顺序保存
        if delta.function.arguments:
            buffer.arguments.append(delta.function.arguments)

    def finish(self) -> tuple[ToolCall, ...]:
        """流结束后，组装所有完整的工具调用。"""

        calls: list[ToolCall] = []

        # 按模型提供的工具调用顺序组装
        for index in sorted(self._buffers):
            buffer = self._buffers[index]

            if not buffer.id or not buffer.name:
                raise IncompleteResponseError(
                    "流式工具调用缺少 ID 或工具名称。"
                )

            calls.append(
                ToolCall(
                    id=buffer.id,
                    name=buffer.name,
                    arguments="".join(buffer.arguments),
                )
            )

        return tuple(calls)