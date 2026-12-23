# 既可以精确捕获某一种异常，也可以统一捕获我们自己定义的所有模型模块异常

class LLMError(Exception):
    """大模型模块的基础异常。"""


class IncompleteResponseError(LLMError):
    """模型响应未完整生成。"""