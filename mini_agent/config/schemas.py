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


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm: LLMConfig

class Settings(BaseModel):
    """程序运行时所需的完整配置。"""

    # 来自 YAML 文件的普通配置
    config: AppConfig

    # 来自环境变量的敏感配置
    api_key: SecretStr