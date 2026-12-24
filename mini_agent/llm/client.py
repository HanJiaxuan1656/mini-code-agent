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

class LLMClient:
    """统一管理大模型客户端，支持流式和非流式调用。"""

    def __init__(self, config: LLMConfig, api_key: str):
        # 保存模型配置，供不同的请求方法复用
        self.config = config

        # 整个客户端生命周期内只初始化一次 SDK 实例
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )

    async def close(self) -> None:
        """关闭客户端并释放底层 HTTP 连接池资源。"""
        await self._client.close()

    async def chat(
            self,
            messages: list[ChatCompletionMessageParam],
    ) -> str:
        """非流式调用模型，等待完整回答。"""

        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
        )

        # 防止模型服务返回空候选列表，导致下标越界
        if not response.choices:
            raise IncompleteResponseError("模型未返回任何候选回答。")

        # 非流式响应同样需要检查生成结束原因
        choice = response.choices[0]
        check_finish_reason(choice.finish_reason)

        return choice.message.content or ""

    async def chat_stream(
            self,
            messages: list[ChatCompletionMessageParam],
    ) -> AsyncIterator[str]:
        """流式调用模型，逐段返回增量文本。"""

        # 复用已经创建的客户端及其底层连接池
        stream = await self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            stream=True,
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