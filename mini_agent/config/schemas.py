# 模式。定义配置的结构、数据类型、默认值和校验约束

from pydantic import BaseModel, ConfigDict, Field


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