from dataclasses import dataclass, field

from openai.types.chat import ChatCompletionMessageToolCallUnion
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall

from mini_agent.llm.exceptions import IncompleteResponseError
from mini_agent.llm.schemas import ToolCall

def _validate_tool_calls(
    calls: list[ToolCall],
) -> tuple[ToolCall, ...]:
    """检查同一次模型响应中的工具调用是否完整，并转换为元组。"""

    # 集合用于记录本次模型响应中已经出现过的工具调用 ID。
    # 每次调用该函数都会重新创建集合，不会影响其他模型决策。
    seen_ids: set[str] = set()

    for call in calls:

        # ID 用于将工具结果与原始调用匹配，工具名称用于查找注册表。
        if not call.id.strip() or not call.name.strip():
            raise IncompleteResponseError(
                "工具调用缺少有效的 ID 或工具名称。"
            )

        # 同一批调用必须能够通过 ID 唯一匹配执行结果。
        # 如果发现重复 ID，整批响应都应在工具执行前被拒绝。
        if call.id in seen_ids:
            raise IncompleteResponseError(
                "同一次模型响应中存在重复的工具调用 ID。"
            )

        # 当前 ID 已经检查通过，记录下来供后续调用检查。
        seen_ids.add(call.id)

    # 全部工具调用检查完成后，再交付给上层 Agent。
    # 和 ChatResult / StreamFinished 的类型一致 这两个类本身都是“只读结果”（@dataclass(frozen=True)），
    # 它们的 tool_calls 字段类型写的就是 tuple[ToolCall, ...]。这里直接返回 tuple(calls)，外面拿到就能直接塞进去，不用再转一次。
    return tuple(calls)


def parse_tool_calls(
    tool_calls: list[ChatCompletionMessageToolCallUnion] | None,
) -> tuple[ToolCall, ...]:
    """将非流式响应中的 SDK 工具调用转换为内部 ToolCall 对象。"""

    # 模型直接回答用户时，可能没有任何工具调用。
    if not tool_calls:
        return ()

    calls: list[ToolCall] = []

    for call in tool_calls:

        # 当前注册表只支持 function 类型的工具。
        if call.type != "function":
            raise IncompleteResponseError(
                "暂不支持该工具调用类型。"
            )

        # SDK 返回的是完整调用，可以直接提取工具名称和参数。
        # arguments 继续保留原始 JSON 字符串，交给注册表解析。
        calls.append(
            ToolCall(
                id=call.id or "",
                name=call.function.name or "",
                arguments=call.function.arguments,
            )
        )

    # 流式和非流式响应共用相同的完整性检查，
    # 避免两种模型请求方式维护不同的校验规则。
    return _validate_tool_calls(calls)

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
        """接收一个流式工具调用片段，并保存到对应的缓冲区。"""

        # 每个 index 对应一次工具调用。
        # 第一次遇到某个 index 时创建缓冲区，
        # 后续相同 index 的片段继续使用原有缓冲区。
        buffer = self._buffers.setdefault(
            delta.index,
            _ToolCallBuffer(),
        )

        if delta.id:

            # 同一个 index 的后续片段可以不再携带 ID，
            # 也可以重复发送相同 ID，但不能改成其他调用的 ID。
            if buffer.id and buffer.id != delta.id:
                raise IncompleteResponseError(
                    "同一工具调用的流式片段出现了冲突的 ID。"
                )

            buffer.id = delta.id

        # 有些数据块只携带调用 ID 或其他元信息，
        # 没有 function 时无需继续提取名称和参数。
        if delta.function is None:
            return

        if delta.function.name:

            # 当前使用的协议按完整工具名称处理 name。
            # 同一个 index 如果出现不同工具名称，拒绝继续拼接。
            if (
                buffer.name
                and buffer.name != delta.function.name
            ):
                raise IncompleteResponseError(
                    "同一工具调用的流式片段出现了冲突的工具名称。"
                )

            buffer.name = delta.function.name

        # arguments 通常会被拆成多个 JSON 字符串片段。
        # 按接收顺序追加，等到流结束后再统一拼接。
        if delta.function.arguments:
            buffer.arguments.append(
                delta.function.arguments
            )

    def finish(self) -> tuple[ToolCall, ...]:
        """流结束后，按工具调用顺序组装所有 ToolCall 对象。"""

        calls: list[ToolCall] = []

        # 不同工具的流式片段可能交替到达，
        # 所以最终按照 index 排序，恢复原始工具调用顺序。
        for index in sorted(self._buffers):

            buffer = self._buffers[index]

            calls.append(
                ToolCall(
                    id=buffer.id,
                    name=buffer.name,

                    # 将同一个工具的参数片段拼接为完整 JSON 字符串。
                    arguments="".join(buffer.arguments),
                )
            )

        # 此处统一检查 ID 和名称是否有效、同一批 ID 是否重复。
        # 参数 JSON 的具体校验仍然由 ToolRegistry.prepare() 负责。
        return _validate_tool_calls(calls)