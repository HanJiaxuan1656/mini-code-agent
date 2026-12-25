from openai.types.chat import ChatCompletionAssistantMessageParam

from mini_agent.llm.schemas import ChatResult


def build_assistant_message(
    result: ChatResult,
) -> ChatCompletionAssistantMessageParam:
    """将模型响应转换为可以加入对话历史的助手消息。"""

    message: ChatCompletionAssistantMessageParam = {
        "role": "assistant",
        "content": result.content,
    }

    # 普通文本回答不需要携带 tool_calls 字段
    if result.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    # 保留模型最初生成的参数字符串
                    "arguments": call.arguments,
                },
            }
            for call in result.tool_calls
        ]

    return message