from collections.abc import AsyncIterator

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from mini_agent.config.schemas import LLMConfig
from mini_agent.llm.exceptions import IncompleteResponseError

def check_finish_reason(finish_reason: str | None) -> None:
    """检查模型是否正常完成本次文本生成。"""

    # 正常生成结束
    if finish_reason == "stop":
        return

    # 达到最大生成长度，回答可能不完整
    if finish_reason == "length":
        raise IncompleteResponseError(
            "模型达到生成长度限制，回答被截断。"
        )

    # 模型输出受到内容过滤
    if finish_reason == "content_filter":
        raise IncompleteResponseError(
            "模型输出受到内容过滤。"
        )

    # 数据流已经结束，但没有收到明确的结束标志
    if finish_reason is None:
        raise IncompleteResponseError(
            "数据流提前结束，未收到模型结束标志。"
        )

    # 当前阶段只支持文本生成，后续再处理工具调用
    raise IncompleteResponseError(
        f"暂不支持的模型结束原因：{finish_reason}"
    )

async def chat(
    config: LLMConfig,
    api_key: str,
    messages: list[ChatCompletionMessageParam],
) -> str:
    async with AsyncOpenAI(
        api_key=api_key,
        base_url=config.base_url,
        timeout=config.timeout,
    ) as client:
        response = await client.chat.completions.create(
            model=config.model,
            messages=messages,
        )

        return response.choices[0].message.content or ""

async def chat_stream(
    config: LLMConfig,
    api_key: str,
    messages: list[ChatCompletionMessageParam],
) -> AsyncIterator[str]:
    """流式调用模型，逐段返回增量文本。"""

    async with AsyncOpenAI(
        api_key=api_key,
        base_url=config.base_url,
        timeout=config.timeout,
    ) as client:
        stream = await client.chat.completions.create(
            model=config.model,
            messages=messages,
            stream=True,  # 开启流式响应
        )

        # 记录模型最终的结束原因，默认尚未收到结束标志
        finish_reason: str | None = None

        # 确保流读取结束或发生异常时释放响应资源
        async with stream:
            async for chunk in stream:
                # 部分数据块可能只包含用量统计等信息
                if not chunk.choices:
                    continue

                choice = chunk.choices[0]

                # 结束原因可能出现在没有正文的最后一个数据块中
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason

                # 提取本次响应新增的文本
                content = choice.delta.content

                # 跳过角色信息、空文本等非正文数据
                if content:
                    yield content

        # 流式响应读取结束后，检查模型是否正常完成生成
        check_finish_reason(finish_reason)