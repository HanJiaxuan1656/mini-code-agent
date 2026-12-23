from openai import AsyncOpenAI

from mini_agent.config.schemas import LLMConfig


async def chat(
    config: LLMConfig,
    api_key: str,
    user_input: str,
) -> str:
    async with AsyncOpenAI(
        api_key=api_key,
        base_url=config.base_url,
        timeout=config.timeout,
    ) as client:
        response = await client.chat.completions.create(
            model=config.model,
            messages=[
                {"role": "user", "content": user_input}
            ],
        )

        return response.choices[0].message.content or ""