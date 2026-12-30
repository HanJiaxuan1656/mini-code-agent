import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
    omit,
)
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionToolUnionParam,
)

from mini_agent.config.schemas import LLMConfig
from mini_agent.llm.exceptions import (
    IncompleteResponseError,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMError,
    LLMHTTPError,
    LLMPermissionError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    LLMTotalTimeoutError,
)
from mini_agent.llm.retry import get_retry_delay
from mini_agent.llm.schemas import (
    ChatResult,
    StreamEvent,
    StreamFinished,
    TextDelta,
    TokenUsage,
    ToolCall,
)
from mini_agent.llm.usage import AttemptUsage, SessionUsage
from mini_agent.llm.tool_calls import (
    ToolCallAccumulator,
    parse_tool_calls,
)

@asynccontextmanager
async def enforce_total_timeout(seconds: int) -> AsyncIterator[None]:
    """限制单次模型调用的总耗时。"""

    # 创建独立的超时控制器
    deadline = asyncio.timeout(seconds)

    try:
        # 从进入上下文开始计时
        async with deadline:
            yield

    except TimeoutError as exc:
        # 只转换由当前超时控制器触发的超时
        if not deadline.expired():
            raise

        raise LLMTotalTimeoutError(
            f"模型调用超过总时间限制（{seconds} 秒），已停止本轮生成。"
        ) from exc

@contextmanager
def translate_llm_errors() -> Iterator[None]:
    """将 OpenAI SDK 的异常转换为项目内部的模型异常。"""

    try:
        # 执行 with 代码块中的模型请求逻辑
        yield

    except APITimeoutError as exc:
        # 超时异常比连接异常更具体，需要优先捕获
        raise LLMTimeoutError(
            "模型请求超时，请稍后重试。"
        ) from exc

    except APIConnectionError as exc:
        # 保留原始异常链，方便后续定位网络问题
        raise LLMConnectionError(
            "模型服务连接失败，请检查网络或接口地址。"
        ) from exc

    except AuthenticationError as exc:
        # 401：身份认证失败，重复请求通常无法解决
        raise LLMAuthenticationError(
            message="身份认证失败，请检查 API Key 是否正确或已过期。",
            status_code=exc.status_code,
        ) from exc

    except PermissionDeniedError as exc:
        # 403：当前账号可能没有对应模型的访问权限
        raise LLMPermissionError(
            message="没有访问该模型的权限，请检查账号权限。",
            status_code=exc.status_code,
        ) from exc


    except RateLimitError as exc:
        # 提取服务端建议的等待时间
        raw_retry_after = exc.response.headers.get("Retry-After")
        retry_after = None

        # 当前版本只处理以非负整数秒表示的 Retry-After
        if raw_retry_after is not None:
            value = raw_retry_after.strip()
            if value.isascii() and value.isdigit():
                retry_after = float(value)

        # 根据业务错误码提供更准确的提示
        if exc.code == "insufficient_quota":
            message = "账户额度不足，请检查模型服务的剩余额度。"
        else:
            message = "模型服务请求受限，请检查请求频率或账户额度。"

        # 保留重试模块需要的结构化信息
        raise LLMRateLimitError(
            message=message,
            status_code=exc.status_code,
            error_code=exc.code,
            retry_after=retry_after,
        ) from exc

    except InternalServerError as exc:
        # 5xx：模型服务端或网关发生异常
        raise LLMServerError(
            message=f"模型服务端异常，HTTP {exc.status_code}。",
            status_code=exc.status_code,
        ) from exc

    except APIStatusError as exc:
        # 统一处理其他 HTTP 状态错误，例如 400、404、422
        raise LLMHTTPError(
            message=f"模型请求失败，HTTP {exc.status_code}，请检查接口地址和请求参数。",
            status_code=exc.status_code,
        ) from exc

    except APIError as exc:
        # 统一转换尚未单独分类的 SDK 异常
        # 只展示异常类型，避免直接输出可能包含敏感信息的响应内容
        raise LLMError(
            f"模型请求失败：{type(exc).__name__}"
        ) from exc

def check_finish_reason(
    finish_reason: str | None,
    tool_calls: tuple[ToolCall, ...] = (),
) -> None:
    """检查模型是否正常完成文本生成或工具调用。"""

    # 正常文本生成结束
    if finish_reason == "stop":
        if tool_calls:
            raise IncompleteResponseError(
                "模型返回了工具调用，但结束标志为 stop。"
            )
        return

    # 模型请求执行工具
    if finish_reason == "tool_calls":
        if not tool_calls:
            raise IncompleteResponseError(
                "模型要求调用工具，但未返回工具调用信息。"
            )
        return

    if finish_reason == "length":
        raise IncompleteResponseError(
            "模型达到生成长度限制，回答被截断。"
        )

    if finish_reason == "content_filter":
        raise IncompleteResponseError(
            "模型输出受到内容过滤。"
        )

    if finish_reason is None:
        raise IncompleteResponseError(
            "数据流提前结束，未收到模型结束标志。"
        )

    raise IncompleteResponseError(
        f"暂不支持的模型结束原因：{finish_reason}"
    )

def parse_usage(usage: CompletionUsage | None) -> TokenUsage | None:
    """将 OpenAI SDK 返回的 Token 用量转换为项目内部数据结构。"""

    # 部分兼容服务商可能不提供用量信息
    # 使用 None 区分用量未知和实际消耗为零
    if usage is None:
        return None

    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None)
    if cached is None:
        cached = getattr(usage, "prompt_cache_hit_tokens", None)
    if type(cached) is not int or not 0 <= cached <= usage.prompt_tokens:
        cached = None

    return TokenUsage(
        cached_tokens=cached,
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
    )

class LLMClient:
    """统一管理大模型客户端，支持流式和非流式调用。"""

    def __init__(self, config: LLMConfig, api_key: str):
        # 保存模型配置，供不同的请求方法复用
        self.config = config
        # 当前客户端会话的累计统计，流式与非流式请求共用
        self.usage = SessionUsage()

        # 整个客户端生命周期内只初始化一次 SDK 实例
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            # 关闭 SDK 内置重试，由项目统一管理重试策略
            max_retries=0,
        )

    async def close(self) -> None:
        """关闭客户端并释放底层 HTTP 连接池资源。"""
        await self._client.close()

    @asynccontextmanager
    async def _track_call(self) -> AsyncIterator[None]:
        """统一管理一次完整模型调用的耗时和总超时。"""

        # 计时覆盖整个请求过程，包括异常处理和重试等待
        with self.usage.track_duration():
            async with enforce_total_timeout(self.config.total_timeout):
                yield

    async def chat(
            self,
            messages: list[ChatCompletionMessageParam],
            *,
            tools: list[ChatCompletionToolUnionParam] | None = None,
    ) -> ChatResult:
        """非流式调用模型，等待完整回答。"""

        # 记录当前已经执行的额外重试次数
        retry_count = 0

        # 所有请求尝试和退避等待共享同一个总时间预算
        async with self._track_call():
            while True:
                try:
                    # 每次实际发起请求时创建独立的统计上下文
                    with self.usage.track_attempt(
                            is_retry=retry_count > 0,
                    ) as attempt:

                        # 将 SDK 异常转换为项目内部异常
                        with translate_llm_errors():
                            response = await self._client.chat.completions.create(
                                model=self.config.model,
                                messages=messages,
                                # 未提供工具时，省略该请求字段
                                tools=tools or omit,
                            )

                        # 请求成功后保存 SDK 返回的实际用量
                        attempt.usage = parse_usage(response.usage)

                    # 请求成功，退出重试循环
                    break

                except LLMError as exc:
                    # 根据异常类型和已重试次数计算等待时间
                    delay = get_retry_delay(
                        error=exc,
                        retry_count=retry_count,
                        config=self.config,
                    )

                    # 不满足重试条件时，将原异常继续向外传播
                    if delay is None:
                        raise

                    # 异步等待，期间允许其他协程执行
                    await asyncio.sleep(delay)

                    # 准备进行下一次额外请求
                    retry_count += 1

        # 防止模型服务返回空候选列表，导致下标越界
        if not response.choices:
            raise IncompleteResponseError("模型未返回任何候选回答。")

        # 非流式响应同样需要检查生成结束原因
        choice = response.choices[0]

        # 将 SDK 的工具调用转换为内部数据结构
        tool_calls = parse_tool_calls(choice.message.tool_calls)

        # 同时检查结束标志和工具调用信息
        check_finish_reason(choice.finish_reason, tool_calls)

        return ChatResult(
            content=choice.message.content or "",
            finish_reason=choice.finish_reason,
            usage=attempt.usage,
            tool_calls=tool_calls,
        )

    async def _stream_once(
        self,
        messages: list[ChatCompletionMessageParam],
        attempt: AttemptUsage,
        *,
        tools: list[ChatCompletionToolUnionParam] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """执行一次流式模型请求，解析文本和工具调用。"""

        # 每次请求独立收集工具调用，避免重试时混入上次的片段
        accumulator = ToolCallAccumulator()

        with translate_llm_errors():
            stream = await self._client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                tools=tools or omit,
                stream=True,
                stream_options={"include_usage": True},
            )

            finish_reason: str | None = None

            async with stream:
                async for chunk in stream:

                    # Token 用量可能位于独立的数据块中
                    if chunk.usage is not None:
                        attempt.usage = parse_usage(chunk.usage)

                    if not chunk.choices:
                        continue

                    choice = chunk.choices[0]

                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason

                    # 收集工具调用片段，暂时不执行
                    if choice.delta.tool_calls:
                        for delta in choice.delta.tool_calls:
                            accumulator.add(delta)

                    # 文本内容仍然实时交付给调用方
                    content = choice.delta.content

                    if content:
                        yield TextDelta(content=content)

        # 所有流式片段接收完成后，组装工具调用
        tool_calls = accumulator.finish()

        # 检查本次生成是否正常结束
        check_finish_reason(finish_reason, tool_calls)

        assert finish_reason is not None

        # 将完整工具调用随结束事件一起交付
        yield StreamFinished(
            finish_reason=finish_reason,
            usage=attempt.usage,
            tool_calls=tool_calls,
        )

    async def chat_stream(
        self,
        messages: list[ChatCompletionMessageParam],
        *,
        tools: list[ChatCompletionToolUnionParam] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """流式调用模型，支持总超时控制和有限次数的自动重试。"""

        # 已执行的额外重试次数
        retry_count = 0

        # 标记是否已经向调用方交付过正文
        has_output = False

        # 所有请求尝试和退避等待共享同一个总时间预算
        async with self._track_call():

            while True:
                try:
                    # 每次流式请求独立统计，重试时创建新的临时统计对象
                    with self.usage.track_attempt(
                            is_retry=retry_count > 0,
                    ) as attempt:

                        async for event in self._stream_once(
                                messages,
                                attempt,
                                tools=tools,
                        ):

                            # 已经输出正文后禁止自动重试
                            if isinstance(event, TextDelta):
                                has_output = True

                            yield event

                    # 正常接收完整回答，结束生成器
                    return

                except LLMError as exc:
                    # 综合判断异常类型、重试次数和当前输出状态
                    delay = get_retry_delay(
                        error=exc,
                        retry_count=retry_count,
                        config=self.config,
                        has_output=has_output,
                    )

                    # 不允许重试，交给上层 CLI 处理
                    if delay is None:
                        raise

                    # 异步退避等待，期间仍然允许用户主动中断
                    await asyncio.sleep(delay)

                    retry_count += 1