import asyncio

import httpx
import pytest

from agent_runtime.providers._retry import is_retryable
from agent_runtime.providers.gemini import AsyncGeminiModel
from agent_runtime.providers.openai import AsyncOpenAIModel


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (503, True),
        (401, False),
        (429, False),
        (500, False),
        (502, False),
        (504, False),
    ],
)
def test_retryable_http_status(status_code: int, expected: bool) -> None:
    request = httpx.Request("POST", "https://model.test/")
    response = httpx.Response(status_code, request=request)

    with pytest.raises(httpx.HTTPStatusError) as raised:
        response.raise_for_status()

    assert is_retryable(raised.value) is expected


@pytest.mark.parametrize(
    ("error_type", "expected"),
    [
        (httpx.ConnectError, True),
        (httpx.ConnectTimeout, True),
        (httpx.ReadTimeout, False),
        (httpx.WriteTimeout, False),
        (httpx.PoolTimeout, False),
        (httpx.ReadError, False),
    ],
)
def test_retryable_transport_error(
    error_type: type[httpx.TransportError], expected: bool
) -> None:
    error = error_type("Simulated transport failure")

    assert is_retryable(error) is expected


@pytest.mark.parametrize("model_class", [AsyncOpenAIModel, AsyncGeminiModel])
@pytest.mark.parametrize("max_retries", [0, 1])
def test_async_model_accepts_max_retries(
    model_class: type[AsyncOpenAIModel | AsyncGeminiModel], max_retries: int
) -> None:
    async def scenario() -> None:
        async with httpx.AsyncClient() as client:
            model_class(
                "test-model",
                api_key="dummy-key",
                client=client,
                max_retries=max_retries,
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("model_class", [AsyncOpenAIModel, AsyncGeminiModel])
@pytest.mark.parametrize("max_retries", [-1, True, False, 1.0, "1", None])
def test_async_model_rejects_invalid_max_retries(
    model_class: type[AsyncOpenAIModel | AsyncGeminiModel], max_retries: object
) -> None:
    async def scenario() -> None:
        async with httpx.AsyncClient() as client:
            with pytest.raises(ValueError, match="max_retries"):
                model_class(
                    "test-model",
                    api_key="dummy-key",
                    client=client,
                    max_retries=max_retries,  # pyright: ignore[reportArgumentType]
                )

    asyncio.run(scenario())
