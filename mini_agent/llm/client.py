from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from mini_agent.config.schemas import LLMConfig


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