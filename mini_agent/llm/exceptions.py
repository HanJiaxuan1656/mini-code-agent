# 既可以精确捕获某一种异常，也可以统一捕获我们自己定义的所有模型模块异常

class LLMError(Exception):
    """大模型模块的基础异常。"""


class IncompleteResponseError(LLMError):
    """模型响应未完整生成。"""

class LLMTimeoutError(LLMError):
    """模型请求超时。"""

class LLMTotalTimeoutError(LLMTimeoutError):
    """单次模型调用超过总时间限制。"""

class LLMConnectionError(LLMError):
    """无法建立或维持与模型服务的网络连接。"""

class LLMHTTPError(LLMError):
    """模型服务返回的 HTTP 错误。"""

    def __init__(self, message: str, status_code: int):
        # 将错误描述交给 Exception 管理
        super().__init__(message)

        # 保留 HTTP 状态码，供后续重试策略判断
        self.status_code = status_code


class LLMAuthenticationError(LLMHTTPError):
    """模型服务身份认证失败。"""


class LLMPermissionError(LLMHTTPError):
    """没有访问模型服务的权限。"""


class LLMRateLimitError(LLMHTTPError):
    """模型服务返回限流或额度相关错误。"""
    def __init__(
        self,
        message: str,
        status_code: int,
        error_code: str | None = None,
        retry_after: float | None = None,
    ):
        super().__init__(message, status_code)

        # 服务商返回的业务错误码，用于区分临时限流和额度耗尽
        self.error_code = error_code

        # 服务端建议的等待时间，单位为秒
        self.retry_after = retry_after


class LLMServerError(LLMHTTPError):
    """模型服务端发生错误。"""