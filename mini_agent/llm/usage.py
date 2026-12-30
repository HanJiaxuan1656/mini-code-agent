from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from dataclasses import dataclass

from mini_agent.llm.schemas import TokenUsage


@dataclass
class AttemptUsage:
    """暂存一次请求尝试中获取到的 Token 用量。"""

    # 请求失败或服务端未返回 Usage 时保持为 None
    usage: TokenUsage | None = None


@dataclass
class SessionUsage:
    """记录当前会话中模型请求的累计用量。"""

    # 实际发起的模型请求次数，包含重试
    request_count: int = 0

    # 额外重试次数，不包含首次请求
    retry_count: int = 0

    # 已获取的 Token 用量
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    # 缓存命中属于输入的一部分，不能重复计入总量。
    cached_tokens: int = 0
    unknown_cache_count: int = 0

    # 未获取到 Usage 的请求次数
    unknown_usage_count: int = 0

    # 累计模型调用耗时，单位为秒
    total_duration: float = 0.0
    # 最近一次完整模型调用的耗时
    last_duration: float = 0.0

    def record_attempt(
        self,
        usage: TokenUsage | None,
        *,
        is_retry: bool = False,
    ) -> None:
        """记录一次实际请求尝试的结果。"""

        self.request_count += 1

        # 只有实际发起了额外请求，才计入重试次数
        if is_retry:
            self.retry_count += 1

        # 未收到用量信息时单独记录，不能视为零消耗
        if usage is None or usage.cached_tokens is None:
            self.unknown_cache_count += 1
        else:
            self.cached_tokens += usage.cached_tokens

        if usage is None:
            self.unknown_usage_count += 1
            return

        # 累加服务端返回的已知 Token 用量
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.total_tokens += usage.total_tokens

    def record_duration(self, duration: float) -> None:
        """记录一次完整模型调用的耗时，包含重试及退避等待。"""

        self.total_duration += duration
        self.last_duration = duration

    @contextmanager
    def track_attempt(
        self,
        *,
        is_retry: bool = False,
    ) -> Iterator[AttemptUsage]:
        """跟踪一次请求尝试，无论成功、失败还是中断都进行统计。"""

        attempt = AttemptUsage()

        try:
            # 将临时统计对象交给请求代码填写
            yield attempt

        finally:
            # 即使请求发生异常，也记录本次尝试
            self.record_attempt(
                usage=attempt.usage,
                is_retry=is_retry,
            )

    @contextmanager
    def track_duration(self) -> Iterator[None]:
        """统计一次完整模型调用的耗时，包含重试和退避等待。"""

        start_time = perf_counter()

        try:
            yield

        finally:
            # 使用单调高精度计时器计算实际经过的时间
            duration = perf_counter() - start_time

            self.record_duration(duration)