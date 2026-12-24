import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, call, patch

import httpx
import pytest

from agent_runtime import AsyncAgent, RunResult, RunTimeoutError
from agent_runtime.providers import _retry
from agent_runtime.providers._retry import is_retryable, retry_after_seconds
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


@pytest.mark.parametrize(
    ("retries_used", "upper_bound"),
    [
        (0, 0.5),
        (1, 1.0),
        (2, 2.0),
        (3, 4.0),
        (4, 8.0),
        (5, 8.0),
        (10_000, 8.0),
    ],
)
@pytest.mark.parametrize("sample", [0.0, 0.25])
def test_backoff_delay_uses_capped_full_jitter(
    retries_used: int, upper_bound: float, sample: float
) -> None:
    with patch.object(_retry, "uniform", return_value=sample) as draw:
        delay = _retry.backoff_delay(retries_used)

    draw.assert_called_once_with(0.0, upper_bound)
    assert delay == sample


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10", 10.0),
        ("0", 0.0),
        (" \t010", 10.0),
        ("Thu, 24 Dec 2026 12:00:10 GMT", 10.0),
        ("Thursday, 24-Dec-26 12:00:10 GMT", 10.0),
        ("Thu Dec 24 12:00:10 2026", 10.0),
        ("Thu, 24 Dec 2026 11:59:59 GMT", 0.0),
        (None, None),
        ("", None),
        ("-1", None),
        ("1.5", None),
        ("1e2", None),
        ("１２", None),
        ("Thu, 31 Feb 2026 12:00:10 GMT", None),
        ("Thu, 24 Dec 2026 12:00:10 GMT, 5", None),
        pytest.param("9" * 400, None, id="overflow"),
    ],
)
def test_retry_after_seconds(value: str | None, expected: float | None) -> None:
    now = datetime(2026, 12, 24, 12, tzinfo=UTC)

    assert retry_after_seconds(value, now=now) == expected


def test_retry_after_resolves_two_digit_year_relative_to_now() -> None:
    now = datetime(2069, 12, 24, 12, tzinfo=UTC)
    value = "Tuesday, 24-Dec-69 12:00:10 GMT"

    assert retry_after_seconds(value, now=now) == 10.0


def test_retry_after_applies_cutoff_only_to_two_digit_years() -> None:
    now = datetime(2026, 12, 24, 12, tzinfo=UTC)
    cutoff = datetime(2076, 12, 24, 12, tzinfo=UTC)
    expected = (cutoff - now).total_seconds()

    at_limit = "Thursday, 24-Dec-76 12:00:00 GMT"
    past_limit = "Friday, 24-Dec-76 12:00:01 GMT"
    explicit_year = "Thu, 24 Dec 2076 12:00:01 GMT"

    assert retry_after_seconds(at_limit, now=now) == expected
    assert retry_after_seconds(past_limit, now=now) == 0.0
    assert retry_after_seconds(explicit_year, now=now) == expected + 1


def _unavailable_error(headers: dict[str, str]) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://model.test/")
    response = httpx.Response(503, headers=headers, request=request)

    with pytest.raises(httpx.HTTPStatusError) as raised:
        response.raise_for_status()

    return raised.value


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10", 10.0),
        ("0", 0.0),
        ("Thu, 24 Dec 2026 12:00:10 GMT", 10.0),
        ("Thu, 24 Dec 2026 11:59:59 GMT", 0.0),
    ],
)
def test_retry_delay_prefers_retry_after(value: str, expected: float) -> None:
    now = datetime(2026, 12, 24, 12, tzinfo=UTC)
    error = _unavailable_error({"retry-after": value})

    with patch.object(_retry, "backoff_delay", return_value=0.3) as backoff:
        delay = _retry.retry_delay(error, retries_used=0, now=now)

    assert delay == expected
    backoff.assert_not_called()


@pytest.mark.parametrize("headers", [{}, {"Retry-After": "later"}])
def test_retry_delay_falls_back_to_backoff(headers: dict[str, str]) -> None:
    now = datetime(2026, 12, 24, 12, tzinfo=UTC)
    error = _unavailable_error(headers)

    with patch.object(_retry, "backoff_delay", return_value=0.3) as backoff:
        delay = _retry.retry_delay(error, retries_used=2, now=now)

    assert delay == 0.3
    backoff.assert_called_once_with(2)


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ConnectTimeout])
def test_retry_delay_for_connection_failure(
    error_type: type[httpx.TransportError],
) -> None:
    now = datetime(2026, 12, 24, 12, tzinfo=UTC)
    error = error_type("Connection failed")

    with patch.object(_retry, "backoff_delay", return_value=0.3) as backoff:
        delay = _retry.retry_delay(error, retries_used=2, now=now)

    assert delay == 0.3
    backoff.assert_called_once_with(2)


def test_retry_model_request_succeeds_after_two_retries() -> None:
    send_once = AsyncMock(
        side_effect=[
            _unavailable_error({"Retry-After": "10"}),
            httpx.ConnectError("Connection refused"),
            "Payment is paid.",
        ]
    )

    with (
        patch.object(_retry, "uniform", return_value=0.25) as draw,
        patch.object(_retry, "sleep") as wait,
    ):
        answer = asyncio.run(_retry.retry_model_request(send_once, max_retries=2))

    assert answer == "Payment is paid."
    assert send_once.await_count == 3
    assert wait.await_args_list == [call(10.0), call(0.25)]
    draw.assert_called_once_with(0.0, 1.0)


@pytest.mark.parametrize(
    ("error", "max_retries"),
    [
        (_unavailable_error({}), 0),
        (httpx.ReadTimeout("No reply"), 2),
        (ValueError("Invalid model response"), 2),
    ],
    ids=["disabled", "read-timeout", "invalid-response"],
)
def test_retry_model_request_stops_immediately(
    error: Exception, max_retries: int
) -> None:
    send_once = AsyncMock(side_effect=[error])

    with patch.object(_retry, "sleep") as wait:
        with pytest.raises(type(error)) as raised:
            asyncio.run(_retry.retry_model_request(send_once, max_retries=max_retries))

    assert raised.value is error
    send_once.assert_awaited_once_with()
    wait.assert_not_awaited()


def test_retry_model_request_raises_last_failure() -> None:
    first = _unavailable_error({"Retry-After": "10"})
    last = _unavailable_error({"Retry-After": "20"})
    send_once = AsyncMock(side_effect=[first, last])

    with patch.object(_retry, "sleep") as wait:
        with pytest.raises(httpx.HTTPStatusError) as raised:
            asyncio.run(_retry.retry_model_request(send_once, max_retries=1))

    assert raised.value is last
    assert send_once.await_count == 2
    wait.assert_awaited_once_with(10.0)


@pytest.mark.parametrize("model_class", [AsyncOpenAIModel, AsyncGeminiModel])
@pytest.mark.parametrize("cancel_by_caller", [False, True], ids=["deadline", "cancel"])
def test_interrupted_backoff_releases_slot(
    model_class: type[AsyncOpenAIModel | AsyncGeminiModel],
    cancel_by_caller: bool,
) -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        start = loop.time()
        elapsed = 0
        requests: list[httpx.Request] = []
        lookups: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal elapsed
            requests.append(request)
            if len(requests) == 1:
                elapsed += 5
                return _payment_call_response(model_class)

            if len(requests) == 2:
                elapsed += 12
                assert b"paid" in request.content
                return httpx.Response(503, headers={"Retry-After": "10"})

            assert b"Missing invoice" in request.content
            if model_class is AsyncOpenAIModel:
                answer = {
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Invoice found"}],
                }
                return httpx.Response(
                    200, json={"status": "completed", "output": [answer]}
                )
            reply = {
                "type": "model_output",
                "content": [{"type": "text", "text": "Invoice found"}],
            }
            return httpx.Response(200, json={"status": "completed", "steps": [reply]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = model_class("test", api_key="dummy", client=client, max_retries=1)
            agent = AsyncAgent(model, max_concurrency=1)

            @agent.tool
            async def lookup_payment(payment_id: str) -> str:
                nonlocal elapsed
                elapsed += 10
                lookups.append(payment_id)
                return "paid"

            with (
                patch.object(loop, "time", lambda: start + elapsed),
                patch.object(_retry, "sleep", wraps=asyncio.sleep) as wait,
            ):
                active = asyncio.create_task(agent.run("Check pay_123", timeout=30))
                await asyncio.sleep(0)
                wait.assert_awaited_once_with(10.0)
                assert elapsed == 27
                assert not active.done()

                queued = asyncio.create_task(agent.run("Missing invoice"))
                await asyncio.sleep(0)
                assert not queued.done()
                assert len(requests) == 2

                if cancel_by_caller:
                    active.cancel()
                else:
                    # Cross the deadline at 30 before the retry at 37.
                    elapsed += 4
                    tick = asyncio.Event()
                    loop.call_at(start + elapsed, tick.set)
                    await tick.wait()

            payment, invoice = await asyncio.wait_for(
                asyncio.gather(active, queued, return_exceptions=True), timeout=5
            )
            if cancel_by_caller:
                assert isinstance(payment, asyncio.CancelledError)
                assert active.cancelled()
            else:
                assert isinstance(payment, RunTimeoutError)

            assert isinstance(invoice, RunResult)
            assert invoice.output == "Invoice found"
            assert len(requests) == 3
            assert lookups == ["pay_123"]

    asyncio.run(scenario())


@pytest.mark.parametrize("model_class", [AsyncOpenAIModel, AsyncGeminiModel])
@pytest.mark.parametrize("failure", ["401", "read-timeout", "invalid-json"])
def test_provider_stops_immediately(
    model_class: type[AsyncOpenAIModel | AsyncGeminiModel], failure: str
) -> None:
    requests: list[httpx.Request] = []
    timeout = httpx.ReadTimeout("No reply")

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if failure == "401":
            return httpx.Response(401, headers={"Retry-After": "10"})
        if failure == "read-timeout":
            raise timeout
        return httpx.Response(200, content=b"not JSON")

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = model_class("test", api_key="dummy", client=client, max_retries=2)
            agent = AsyncAgent(model)

            if failure == "401":
                with pytest.raises(httpx.HTTPStatusError) as raised:
                    await agent.run("Check pay_123")
                assert raised.value.response.status_code == 401
            elif failure == "read-timeout":
                with pytest.raises(httpx.ReadTimeout) as timed_out:
                    await agent.run("Check pay_123")
                assert timed_out.value is timeout
            else:
                with pytest.raises(ValueError, match="invalid JSON"):
                    await agent.run("Check pay_123")

    with patch.object(_retry, "sleep") as wait:
        asyncio.run(scenario())

    assert len(requests) == 1
    wait.assert_not_awaited()


@pytest.mark.parametrize("model_class", [AsyncOpenAIModel, AsyncGeminiModel])
@pytest.mark.parametrize("recover", [True, False], ids=["recover", "exhaust"])
def test_provider_retries_connection_failures(
    model_class: type[AsyncOpenAIModel | AsyncGeminiModel], recover: bool
) -> None:
    requests: list[httpx.Request] = []
    last = httpx.Response(503, headers={"Retry-After": "10"})

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            raise httpx.ConnectError("Connection refused")
        if len(requests) == 2:
            raise httpx.ConnectTimeout("Timed out connecting")
        assert len(requests) == 3
        if not recover:
            return last

        return _paid_response(model_class)

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = model_class("test", api_key="dummy", client=client, max_retries=2)
            agent = AsyncAgent(model)

            if recover:
                result = await agent.run("Check pay_123")
                assert result.output == "Payment is paid."
            else:
                with pytest.raises(httpx.HTTPStatusError) as raised:
                    await agent.run("Check pay_123")
                assert raised.value.response is last

    with (
        patch.object(_retry, "uniform", return_value=0.25),
        patch.object(_retry, "sleep") as wait,
    ):
        asyncio.run(scenario())

    assert len(requests) == 3
    assert requests[0].content == requests[1].content == requests[2].content
    assert wait.await_args_list == [call(0.25), call(0.25)]


def _payment_call_response(
    model_class: type[AsyncOpenAIModel | AsyncGeminiModel],
) -> httpx.Response:
    if model_class is AsyncOpenAIModel:
        tool_call = {
            "type": "function_call",
            "call_id": "call_42",
            "name": "lookup_payment",
            "arguments": '{"payment_id": "pay_123"}',
        }
        return httpx.Response(200, json={"status": "completed", "output": [tool_call]})
    step = {
        "type": "function_call",
        "id": "call_42",
        "name": "lookup_payment",
        "arguments": {"payment_id": "pay_123"},
    }
    return httpx.Response(200, json={"status": "requires_action", "steps": [step]})


def _paid_response(
    model_class: type[AsyncOpenAIModel | AsyncGeminiModel],
) -> httpx.Response:
    if model_class is AsyncOpenAIModel:
        answer = {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Payment is paid."}],
        }
        return httpx.Response(200, json={"status": "completed", "output": [answer]})
    reply = {
        "type": "model_output",
        "content": [{"type": "text", "text": "Payment is paid."}],
    }
    return httpx.Response(200, json={"status": "completed", "steps": [reply]})


@pytest.mark.parametrize("model_class", [AsyncOpenAIModel, AsyncGeminiModel])
@pytest.mark.parametrize("tool_fails", [False, True], ids=["per-request", "tool-error"])
def test_retries_apply_only_to_model_requests(
    model_class: type[AsyncOpenAIModel | AsyncGeminiModel], tool_fails: bool
) -> None:
    bodies: list[bytes] = []
    lookups: list[str] = []
    failure = httpx.ConnectError("Payment service unavailable")

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        if tool_fails:
            assert len(bodies) == 1
            return _payment_call_response(model_class)
        if len(bodies) in (1, 3):
            return httpx.Response(503, headers={"Retry-After": "1"})
        if len(bodies) == 2:
            return _payment_call_response(model_class)
        assert len(bodies) == 4
        return _paid_response(model_class)

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = model_class("test", api_key="dummy", client=client, max_retries=1)
            agent = AsyncAgent(model)

            @agent.tool
            async def lookup_payment(payment_id: str) -> str:
                lookups.append(payment_id)
                if tool_fails:
                    raise failure
                return "paid"

            if tool_fails:
                with pytest.raises(httpx.ConnectError) as raised:
                    await agent.run("Check pay_123", max_tool_calls=1)
                assert raised.value is failure
            else:
                result = await agent.run("Check pay_123", max_tool_calls=1)
                assert result.output == "Payment is paid."

    with patch.object(_retry, "sleep") as wait:
        asyncio.run(scenario())

    assert lookups == ["pay_123"]
    if tool_fails:
        assert len(bodies) == 1
        wait.assert_not_awaited()
    else:
        assert len(bodies) == 4
        assert bodies[0] == bodies[1]
        assert bodies[2] == bodies[3]
        assert b"paid" not in bodies[0]
        assert b"paid" in bodies[2]
        assert wait.await_args_list == [call(1.0), call(1.0)]
