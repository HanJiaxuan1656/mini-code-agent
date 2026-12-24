import random

from mini_agent.config.schemas import LLMConfig
from mini_agent.llm.exceptions import (
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    LLMTotalTimeoutError,
)


def should_retry(
    error: LLMError,
    retry_count: int,
    config: LLMConfig,
    *,
    has_output: bool = False,
) -> bool:
    """根据异常类型、重试次数和输出状态判断是否允许重试。"""

    # 已经达到最大额外重试次数
    if retry_count >= config.max_retries:
        return False

    # 已经向用户输出正文，避免重新请求造成重复输出
    if has_output:
        return False

    # 总时间预算已经耗尽，不允许继续重试
    # 必须在 LLMTimeoutError 之前判断，因为它是其子类
    if isinstance(error, LLMTotalTimeoutError):
        return False

    # 网络连接失败或普通网络超时，可以尝试恢复
    if isinstance(error, (LLMConnectionError, LLMTimeoutError)):
        return True

    # 只对常见的临时性服务端错误进行重试
    if isinstance(error, LLMServerError):
        return error.status_code in {500, 502, 503, 504}

    if isinstance(error, LLMRateLimitError):
        # 只对明确识别出的临时限流进行重试
        if error.error_code != "rate_limit_exceeded":
            return False

        # 服务端要求的等待时间超过本项目允许的上限时，放弃自动重试
        if (
            error.retry_after is not None
            and error.retry_after > config.retry_max_delay
        ):
            return False

        return True

    # 其他异常默认不重试，包括认证失败、权限不足和未分类的 429
    return False



def calculate_delay(
    retry_count: int,
    config: LLMConfig,
    *,
    retry_after: float | None = None,
) -> float:
    """使用指数退避和 Equal Jitter 计算重试等待时间。"""

    # retry_count 从 0 开始，第一次重试使用基础等待时间
    delay = config.retry_base_delay * (2 ** retry_count)

    # 限制单次最大退避时间
    delay = min(delay, config.retry_max_delay)

    # Equal Jitter：在退避时间的 50%～100% 之间随机等待
    jitter_delay = random.uniform(delay / 2, delay)

    # 服务端提供等待时间时，不能早于其建议时间重新请求
    if retry_after is not None:
        return max(jitter_delay, retry_after)

    return jitter_delay

def get_retry_delay(
    error: LLMError,
    retry_count: int,
    config: LLMConfig,
    *,
    has_output: bool = False,
) -> float | None:
    """综合判断重试策略，返回等待秒数；None 表示不允许重试。"""

    # 先判断当前请求是否满足重试条件
    if not should_retry(
        error,
        retry_count,
        config,
        has_output=has_output,
    ):
        return None

    # 只有明确的限流异常才需要考虑服务端建议等待时间
    retry_after = None

    if isinstance(error, LLMRateLimitError):
        retry_after = error.retry_after

    # 计算指数退避和随机抖动后的最终等待时间
    return calculate_delay(
        retry_count,
        config,
        retry_after=retry_after,
    )