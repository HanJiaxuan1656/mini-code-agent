from dataclasses import dataclass


@dataclass(frozen=True)
class TokenUsage:
    """一次模型请求返回的 Token 用量。"""

    input_tokens: int
    output_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class ChatResult:
    """一次模型调用的完整回答，适用于流式和非流式结果。"""

    content: str
    finish_reason: str

    # 部分模型服务可能不返回用量信息
    usage: TokenUsage | None = None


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


# 当前模型客户端支持的流式事件类型
StreamEvent = TextDelta | StreamFinished