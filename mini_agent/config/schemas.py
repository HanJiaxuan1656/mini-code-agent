# 模式。定义配置的结构、数据类型、默认值和校验约束

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class LLMConfig(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        str_min_length=1,
        extra="forbid",
    )

    model: str
    base_url: str
    timeout: int = Field(default=60, gt=0)
    # 单次模型调用的总时间限制，包含请求建立和响应读取
    total_timeout: int = Field(default=300, gt=0)
    # 最大额外重试次数，0 表示关闭自动重试
    max_retries: int = Field(default=2, ge=0)

    # 第一次重试前的基础等待时间，单位为秒
    retry_base_delay: float = Field(default=1.0, gt=0)

    # 单次重试等待时间的上限，防止退避时间过长
    retry_max_delay: float = Field(default=30.0, gt=0)

class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm: LLMConfig

class Settings(BaseModel):
    """程序运行时所需的完整配置。"""

    # 来自 YAML 文件的普通配置
    config: AppConfig

    # 来自环境变量的敏感配置
    api_key: SecretStr