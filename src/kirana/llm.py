import asyncio
import json
from functools import cache
from typing import Literal, TypeVar, cast

from openai import APIStatusError, APITimeoutError, AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from kirana.budget import DeadlineExceeded, RequestBudget
from kirana.config import get_settings

T = TypeVar("T", bound=BaseModel)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    model: str


class LLMRateLimitError(RuntimeError):
    pass


class LLMResponseError(RuntimeError):
    pass


@cache
def get_client(provider: str) -> AsyncOpenAI:
    if provider != "groq":
        raise ValueError("Unsupported model provider")
    settings = get_settings()
    if not settings.groq_api_key.get_secret_value():
        raise ValueError("GROQ_API_KEY is required")
    return AsyncOpenAI(
        api_key=settings.groq_api_key.get_secret_value(),
        base_url="https://api.groq.com/openai/v1",
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
    )


def _transient(error: BaseException) -> bool:
    return isinstance(error, APITimeoutError) or (
        isinstance(error, APIStatusError) and 500 <= error.status_code < 600
    )


async def _chat(
    messages: list[Message],
    model: str,
    temperature: float,
    budget: RequestBudget | None,
    json_mode: bool,
) -> tuple[str, Usage]:
    settings = get_settings()
    if budget is None:
        budget = RequestBudget(
            settings.graph_token_budget,
            settings.request_timeout_seconds,
            settings.llm_min_interval_seconds,
        )
    provider, separator, model_name = model.partition("/")
    if not separator or not model_name:
        raise ValueError("Model must include a provider prefix")
    client = get_client(provider)
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(settings.llm_max_attempts),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(_transient),
        sleep=asyncio.sleep,
        reraise=True,
    ):
        with attempt:
            await budget.reserve()
            try:
                async with asyncio.timeout(budget.remaining_seconds):
                    response = await client.chat.completions.create(
                        messages=cast(
                            list[ChatCompletionMessageParam],
                            [message.model_dump() for message in messages],
                        ),
                        model=model_name,
                        temperature=temperature,
                        response_format={"type": "json_object" if json_mode else "text"},
                        timeout=min(settings.llm_timeout_seconds, budget.remaining_seconds),
                    )
            except APIStatusError as error:
                if error.status_code == 429:
                    raise LLMRateLimitError("Provider rate limit reached; try later") from None
                raise
            except TimeoutError:
                raise DeadlineExceeded("Request deadline exceeded") from None
            if response.usage is None:
                raise LLMResponseError("Provider response did not include token usage")
            usage = Usage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                model=model,
            )
            budget.charge(usage)
            if not response.choices or response.choices[0].message.content is None:
                raise LLMResponseError("Provider response did not include text")
            return response.choices[0].message.content, usage
    raise LLMResponseError("Provider did not return a response")


async def chat(
    messages: list[Message],
    model: str,
    temperature: float = 0,
    *,
    budget: RequestBudget | None = None,
) -> tuple[str, Usage]:
    return await _chat(messages, model, temperature, budget, json_mode=False)


async def chat_json(
    messages: list[Message],
    schema: type[T],
    model: str,
    *,
    budget: RequestBudget | None = None,
) -> tuple[T, Usage]:
    instruction = Message(
        role="system",
        content=(
            "Return a JSON object matching this schema: " + json.dumps(schema.model_json_schema())
        ),
    )
    text, usage = await _chat([instruction, *messages], model, 0, budget, json_mode=True)
    return schema.model_validate_json(text), usage
