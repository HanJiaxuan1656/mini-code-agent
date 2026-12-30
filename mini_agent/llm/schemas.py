from dataclasses import dataclass


@dataclass(frozen=True)
class TokenUsage:
    """一次模型请求返回的 Token 用量。"""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_tokens: int | None = None


@dataclass(frozen=True)
class ToolCall:
    """模型请求执行的一次工具调用。"""

    # 本次调用的唯一标识，用于匹配工具执行结果
    id: str

    # 模型希望调用的工具名称
    name: str

    # 保留模型返回的原始 JSON 字符串，执行时再解析
    arguments: str

@dataclass(frozen=True)
class ChatResult:
    """一次模型调用的完整结果。"""

    content: str
    finish_reason: str

    # 部分模型服务可能不返回用量信息
    usage: TokenUsage | None = None

    # 模型可能不调用工具，也可能请求一次或多次工具调用
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class TextDelta:
    """流式响应中的增量文本事件。"""

    content: str


@dataclass(frozen=True)
class StreamFinished:
    """流式生成正常结束时返回的事件。"""

    finish_reason: str

    # 只有服务端提供了用量信息时才包含 TokenUsage
    usage: TokenUsage | None = None

    # 流式片段全部接收并拼接完成后，再交付完整工具调用
    tool_calls: tuple[ToolCall, ...] = ()


# 当前模型客户端支持的流式事件类型
StreamEvent = TextDelta | StreamFinished