import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from decimal import Decimal
from unittest.mock import patch

import httpx
import pytest

from agent_runtime import Agent, AsyncAgent, RunResult
from agent_runtime.messages import Message, Role, ToolCall
from agent_runtime.providers import _retry
from agent_runtime.providers.gemini import AsyncGeminiModel, GeminiModel
from agent_runtime.usage import TokenUsage


def test_request_translation_and_authentication_failure() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            401,
            json={"error": {"message": "Unauthorized"}},
        )

    messages = [
        Message(role=Role.SYSTEM, content=" Be concise. "),
        Message(role=Role.USER, content="Hello\n"),
        Message(role=Role.ASSISTANT, content=""),
        Message(role=Role.USER, content="Continue"),
    ]
    original = tuple(messages)

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        timeout=10.0,
    ) as client:
        model = GeminiModel(
            "test-model",
            api_key="dummy-key",
            client=client,
        )

        with pytest.raises(httpx.HTTPStatusError) as raised:
            model.generate(messages)

        assert raised.value.response.status_code == 401
        assert not client.is_closed

    assert tuple(messages) == original
    assert len(requests) == 1

    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == (
        "https://generativelanguage.googleapis.com/v1/interactions"
    )
    assert request.headers["x-goog-api-key"] == "dummy-key"
    assert request.headers["content-type"] == "application/json"
    assert "api-revision" not in request.headers
    assert json.loads(request.content) == {
        "model": "test-model",
        "system_instruction": " Be concise. ",
        "input": [
            {
                "type": "user_input",
                "content": [{"type": "text", "text": "Hello\n"}],
            },
            {
                "type": "model_output",
                "content": [{"type": "text", "text": ""}],
            },
            {
                "type": "user_input",
                "content": [{"type": "text", "text": "Continue"}],
            },
        ],
        "store": False,
    }


def _model_output(*parts: dict[str, object]) -> dict[str, object]:
    return {"type": "model_output", "content": list(parts)}


def test_async_agent_yields_while_waiting_for_gemini() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        requests: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            started.set()
            await release.wait()
            answer = _model_output({"type": "text", "text": "Billing"})
            return httpx.Response(200, json={"status": "completed", "steps": [answer]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model, system_prompt="Route support tickets.")
            pending = asyncio.create_task(agent.run("I was charged twice."))

            await started.wait()
            assert not pending.done()
            release.set()

            result = await pending
            assert result.output == "Billing"
            assert len(requests) == 1
            assert not client.is_closed

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_async_agent_replays_signed_history() -> None:
    requests: list[httpx.Request] = []
    ticket = "I was charged twice."
    follow_up = "What should I include?"
    signed_steps = [
        {"type": "thought", "signature": "billing-sig"},
        _model_output({"type": "text", "text": "Billing"}),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200, json={"status": "completed", "steps": signed_steps}
            )
        answer = _model_output({"type": "text", "text": "Both charge dates."})
        return httpx.Response(200, json={"status": "completed", "steps": [answer]})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model, system_prompt="Route support tickets.")
            first = await agent.run(ticket)
            assert first.output == "Billing"
            assert len(requests) == 1
            second = await agent.run(follow_up, message_history=first.messages)
            assert second.output == "Both charge dates."
            assert not client.is_closed

    asyncio.run(scenario())

    assert len(requests) == 2
    for request in requests:
        assert request.method == "POST"
        assert (
            str(request.url)
            == "https://generativelanguage.googleapis.com/v1/interactions"
        )
        assert request.headers["x-goog-api-key"] == "dummy-key"
        assert "api-revision" not in request.headers

    first_input = {"type": "user_input", "content": [{"type": "text", "text": ticket}]}
    first_payload = {
        "model": "test-model",
        "system_instruction": "Route support tickets.",
        "input": [first_input],
        "store": False,
    }
    assert json.loads(requests[0].content) == first_payload
    assert json.loads(requests[1].content) == {
        **first_payload,
        "input": [
            first_input,
            *signed_steps,
            {"type": "user_input", "content": [{"type": "text", "text": follow_up}]},
        ],
    }


@pytest.mark.parametrize("thought_count", [0, 2])
@pytest.mark.parametrize("fail_follow_up", [False, True], ids=["success", "retry"])
def test_async_gemini_payment_lookup(thought_count: int, fail_follow_up: bool) -> None:
    prompt = "Is payment pay_123 paid?"
    requests: list[httpx.Request] = []
    calls: list[str] = []
    thoughts = [
        {"type": "thought", "signature": f"tool-sig-{i + 1}"}
        for i in range(thought_count)
    ]
    call = {
        "type": "function_call",
        "id": "call_42",
        "name": "lookup_payment",
        "arguments": {"payment_id": "pay_123"},
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={
                    "status": "requires_action",
                    "steps": [*thoughts, call],
                    "usage": {
                        "total_input_tokens": 100,
                        "total_output_tokens": 10,
                        "total_tokens": 110,
                    },
                },
            )
        if fail_follow_up and len(requests) == 2:
            return httpx.Response(503, headers={"Retry-After": "10"})

        answer = _model_output({"type": "text", "text": "Payment is paid."})
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "steps": [answer],
                "usage": {
                    "total_input_tokens": 150,
                    "total_output_tokens": 5,
                    "total_thought_tokens": 7,
                    "total_tokens": 162,
                },
            },
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel(
                "test-model",
                api_key="dummy-key",
                client=client,
                max_retries=1 if fail_follow_up else 0,
            )
            agent = AsyncAgent(model)

            @agent.tool
            async def lookup_payment(payment_id: str) -> str:
                calls.append(payment_id)
                return "paid"

            result = await agent.run(prompt, max_tool_calls=1)
            assert result.output == "Payment is paid."
            _, lookup, _, reply = result.messages
            assert isinstance(lookup, ToolCall)
            assert isinstance(reply, Message)
            assert lookup.usage == TokenUsage(100, 10, 110)
            assert reply.usage == TokenUsage(150, 5, 162)
            assert result.usage == TokenUsage(250, 15, 272)
            estimate = result.usage.estimate_cost(
                input_per_million=Decimal("2"),
                output_per_million=Decimal("8"),
            )
            assert estimate is None
            assert not client.is_closed

    with patch.object(_retry, "sleep") as wait:
        asyncio.run(scenario())

    assert calls == ["pay_123"]
    if fail_follow_up:
        assert len(requests) == 3
        assert requests[2].content == requests[1].content
        wait.assert_awaited_once_with(10.0)
    else:
        assert len(requests) == 2
        wait.assert_not_awaited()

    first = json.loads(requests[0].content)
    second = json.loads(requests[1].content)
    assert first["store"] is False and second["store"] is False
    assert first.get("tools") == [
        {
            "type": "function",
            "name": "lookup_payment",
            "parameters": {
                "type": "object",
                "properties": {"payment_id": {"type": "string"}},
                "required": ["payment_id"],
                "additionalProperties": False,
            },
        }
    ]
    assert second["tools"] == first["tools"]
    assert first["input"] == [
        {"type": "user_input", "content": [{"type": "text", "text": prompt}]}
    ]
    assert second["input"] == [
        *first["input"],
        *thoughts,
        call,
        {
            "type": "function_result",
            "name": "lookup_payment",
            "call_id": "call_42",
            "result": "paid",
        },
    ]


def test_async_gemini_replays_signed_history_without_rerunning_tool() -> None:
    prompt = "Is payment pay_123 paid?"
    follow_up = "Which payment did you check?"
    requests: list[httpx.Request] = []
    calls: list[str] = []
    tool_steps = [
        {"type": "thought", "signature": "tool-sig-1"},
        {"type": "thought", "signature": "tool-sig-2"},
        {
            "type": "function_call",
            "id": "call_42",
            "name": "lookup_payment",
            "arguments": {"payment_id": "pay_123"},
        },
    ]
    answer_steps = [
        _model_output({"type": "text", "text": "Payment is "}),
        {"type": "thought", "signature": "answer-sig"},
        _model_output({"type": "text", "text": "paid."}),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200, json={"status": "requires_action", "steps": tool_steps}
            )
        if len(requests) == 2:
            return httpx.Response(
                200, json={"status": "completed", "steps": answer_steps}
            )
        reply = _model_output({"type": "text", "text": "pay_123"})
        return httpx.Response(200, json={"status": "completed", "steps": [reply]})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model)

            @agent.tool
            async def lookup_payment(payment_id: str) -> str:
                calls.append(payment_id)
                return "paid"

            first = await agent.run(prompt, max_tool_calls=1)
            assert first.output == "Payment is paid."
            assert calls == ["pay_123"]
            assert len(requests) == 2

            second = await agent.run(follow_up, message_history=first.messages)
            assert second.output == "pay_123"

    asyncio.run(scenario())

    assert calls == ["pay_123"]
    assert len(requests) == 3
    payloads = [json.loads(request.content) for request in requests]
    assert all(payload["store"] is False for payload in payloads)
    history = [
        {"type": "user_input", "content": [{"type": "text", "text": prompt}]},
        *tool_steps,
        {
            "type": "function_result",
            "name": "lookup_payment",
            "call_id": "call_42",
            "result": "paid",
        },
    ]
    assert payloads[1]["input"] == history
    assert payloads[2]["input"] == [
        *history,
        *answer_steps,
        {"type": "user_input", "content": [{"type": "text", "text": follow_up}]},
    ]


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("refund_payment", {"payment_id": "pay_123"}, "unadvertised tool"),
        ("lookup_payment", {"payment_id": 123}, "Invalid argument 'payment_id'"),
    ],
    ids=["unadvertised-tool", "wrong-payment-id-type"],
)
def test_async_gemini_rejects_invalid_call(
    name: str, arguments: dict[str, object], error: str
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        call = {
            "type": "function_call",
            "id": "call_42",
            "name": name,
            "arguments": arguments,
        }
        return httpx.Response(200, json={"status": "requires_action", "steps": [call]})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model)

            @agent.tool
            async def lookup_payment(payment_id: str) -> str:
                pytest.fail("Invalid request reached lookup_payment")

            with pytest.raises(ValueError, match=error):
                await agent.run("Is payment pay_123 paid?", max_tool_calls=1)

    asyncio.run(scenario())
    assert len(requests) == 1


def test_async_gemini_stops_before_repeating_lookup() -> None:
    requests: list[httpx.Request] = []
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert len(requests) <= 2
        call = {
            "type": "function_call",
            "id": f"call_{len(requests)}",
            "name": "lookup_payment",
            "arguments": {"payment_id": "pay_123"},
        }
        return httpx.Response(200, json={"status": "requires_action", "steps": [call]})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model)

            @agent.tool
            async def lookup_payment(payment_id: str) -> str:
                calls.append(payment_id)
                return "paid"

            with pytest.raises(RuntimeError, match="Maximum tool calls exceeded"):
                await agent.run("Is payment pay_123 paid?", max_tool_calls=1)

    asyncio.run(scenario())

    assert calls == ["pay_123"]
    assert len(requests) == 2
    assert json.loads(requests[1].content)["input"][-1] == {
        "type": "function_result",
        "name": "lookup_payment",
        "call_id": "call_1",
        "result": "paid",
    }


def test_agent_sends_previous_turn_in_second_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        step = _model_output({"type": "text", "text": "  Hi\n"})
        return httpx.Response(200, json={"status": "completed", "steps": [step]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)
        agent = Agent(model, system_prompt="Be concise.")
        first = agent.run("Hello")
        agent.run("Continue", message_history=first.messages)

    assert len(requests) == 2
    payload = json.loads(requests[1].content)
    assert payload["system_instruction"] == "Be concise."
    assert payload["input"] == [
        {"type": "user_input", "content": [{"type": "text", "text": "Hello"}]},
        {"type": "model_output", "content": [{"type": "text", "text": "  Hi\n"}]},
        {"type": "user_input", "content": [{"type": "text", "text": "Continue"}]},
    ]


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        pytest.param(
            [
                {
                    "type": "thought",
                    "summary": [{"type": "text", "text": "Not answer text."}],
                },
                _model_output(
                    {"type": "text", "text": "  Hello"},
                    {"type": "text", "text": ", world"},
                ),
                _model_output({"type": "text", "text": "!\n"}),
            ],
            "  Hello, world!\n",
            id="ordered-answer-excludes-thought",
        ),
        pytest.param(
            [_model_output({"type": "text", "text": ""})],
            "",
            id="present-empty-text",
        ),
    ],
)
def test_agent_returns_completed_text(steps: list[object], expected: str) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "completed", "steps": steps})

    with httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)
        result = Agent(model, system_prompt="Be concise.").run("Hi")
        assert not client.is_closed

    assert len(requests) == 1
    assert result == RunResult(
        output=expected,
        messages=(
            Message(role=Role.SYSTEM, content="Be concise."),
            Message(role=Role.USER, content="Hi"),
            Message(role=Role.ASSISTANT, content=expected),
        ),
    )


@pytest.mark.parametrize(
    "status",
    [
        "in_progress",
        "requires_action",
        "failed",
        "cancelled",
        "incomplete",
        "requires_continuation",
        "unknown",
        None,
    ],
)
def test_rejects_non_completed_interaction(status: str | None) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": status,
                "steps": [_model_output({"type": "text", "text": "Partial answer"})],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)
        with pytest.raises(ValueError, match="completed Gemini interaction"):
            model.generate((Message(role=Role.USER, content="Hi"),))


@pytest.mark.parametrize(
    ("body", "error"),
    [
        pytest.param([], "response must be an object", id="non-object-root"),
        pytest.param({}, "completed Gemini interaction", id="missing-status"),
        pytest.param(
            {"status": "completed"}, "steps must be an array", id="missing-steps"
        ),
        pytest.param(
            {"status": "completed", "steps": {}},
            "steps must be an array",
            id="non-array-steps",
        ),
        pytest.param(
            {"status": "completed", "steps": []},
            "no answer text",
            id="no-steps",
        ),
        pytest.param(
            {"status": "completed", "steps": [{"type": "thought"}]},
            "no answer text",
            id="thought-only",
        ),
        pytest.param(
            {"status": "completed", "steps": [None]},
            "step must be an object",
            id="non-object-step",
        ),
        pytest.param(
            {"status": "completed", "steps": [{"type": "model_output"}]},
            "content must be an array",
            id="missing-content",
        ),
        pytest.param(
            {
                "status": "completed",
                "steps": [{"type": "model_output", "content": [42]}],
            },
            "content part must be an object",
            id="non-object-content-part",
        ),
        pytest.param(
            {"status": "completed", "steps": [_model_output({"type": "text"})]},
            "text field must be a string",
            id="missing-text",
        ),
        pytest.param(
            {
                "status": "completed",
                "steps": [_model_output({"type": "text", "text": 42})],
            },
            "text field must be a string",
            id="non-string-text",
        ),
        pytest.param(
            {
                "status": "completed",
                "steps": [
                    _model_output(
                        {"type": "text", "text": "Partial answer"},
                        {"type": "image", "mime_type": "image/png", "data": "AA=="},
                    )
                ],
            },
            "Unsupported Gemini content part",
            id="media-after-text",
        ),
        pytest.param(
            {
                "status": "completed",
                "steps": [
                    _model_output({"type": "text", "text": "Partial answer"}),
                    {
                        "type": "function_call",
                        "id": "call-1",
                        "name": "lookup",
                        "arguments": dict[str, object](),
                    },
                ],
            },
            "Unsupported Gemini step",
            id="tool-call-after-text",
        ),
        pytest.param(
            {"status": "completed", "steps": [{"type": "unexpected"}]},
            "Unsupported Gemini step",
            id="unknown-step",
        ),
    ],
)
def test_rejects_unusable_response(body: object, error: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    with httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)
        with pytest.raises(ValueError, match=error):
            model.generate((Message(role=Role.USER, content="Hi"),))


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (b"not JSON", "invalid JSON"),
        (b'{"status":"failed","status":"completed","steps":[]}', "invalid JSON"),
        (b'{"status":"failed"}', "Expected a completed Gemini interaction"),
        (b'{"status":"completed","steps":[]}', "no answer text"),
        (
            b'{"status":"requires_action","steps":[{"type":"thought","signature":"sig"},'
            b'{"type":"function_call","id":"call_1","name":"refund","arguments":{}}]}',
            "unadvertised tool: 'refund'",
        ),
    ],
    ids=["invalid-json", "duplicate-key", "failed", "empty-answer", "unexpected-call"],
)
def test_async_agent_rejects_invalid_reply(body: bytes, error: str) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=body)

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel("test-model", api_key="dummy-key", client=client)
            with pytest.raises(ValueError, match=error):
                await AsyncAgent(model).run("I was charged twice.")
            assert not client.is_closed

    asyncio.run(scenario())
    assert len(requests) == 1


def test_rejects_invalid_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not JSON")

    with httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)
        with pytest.raises(ValueError, match="invalid JSON"):
            model.generate((Message(role=Role.USER, content="Hi"),))


@pytest.mark.parametrize(
    "status_code",
    [429, 503, None],
    ids=["rate-limit", "unavailable", "timeout"],
)
def test_http_failure_propagates_without_retrying(
    status_code: int | None,
) -> None:
    requests: list[httpx.Request] = []
    timeout = httpx.ReadTimeout("Simulated read timeout")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(204)
        if status_code is None:
            raise timeout
        return httpx.Response(status_code, content=b"Upstream error")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)

        with pytest.raises(httpx.HTTPError) as raised:
            model.generate((Message(role=Role.USER, content="Hi"),))

        if status_code is None:
            assert raised.value is timeout
        else:
            assert isinstance(raised.value, httpx.HTTPStatusError)
            assert raised.value.response.status_code == status_code

        assert len(requests) == 1
        assert client.get("https://example.test/health").status_code == 204


@pytest.mark.parametrize(
    "status_code",
    [307, 429, 503, None],
    ids=["redirect", "rate-limit", "unavailable", "timeout"],
)
def test_async_http_failure_propagates_without_retrying(
    status_code: int | None,
) -> None:
    requests: list[httpx.Request] = []
    timeout = httpx.ReadTimeout("Simulated read timeout")

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if status_code is None:
            raise timeout
        if status_code == 307:
            return httpx.Response(307, headers={"Location": "https://example.test/"})
        return httpx.Response(status_code, content=b"Upstream error")

    async def scenario() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            transport=transport, follow_redirects=True
        ) as client:
            model = AsyncGeminiModel("test-model", api_key="dummy-key", client=client)
            with pytest.raises(httpx.HTTPError) as raised:
                await AsyncAgent(model).run("I was charged twice.")

            if status_code is None:
                assert raised.value is timeout
            else:
                assert isinstance(raised.value, httpx.HTTPStatusError)
                assert raised.value.response.status_code == status_code
            assert not client.is_closed

    asyncio.run(scenario())
    assert len(requests) == 1


def test_redirect_is_not_followed_when_client_enables_redirects() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                307,
                headers={"Location": "https://redirect.example.test/target"},
            )
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "steps": [_model_output({"type": "text", "text": "Redirected"})],
            },
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    ) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)

        with pytest.raises(httpx.HTTPStatusError) as raised:
            model.generate((Message(role=Role.USER, content="Hi"),))

        assert raised.value.response.status_code == 307
        assert not client.is_closed

    assert len(requests) == 1


@pytest.mark.parametrize(
    "roles",
    [
        pytest.param((Role.USER, Role.SYSTEM), id="late-system"),
        pytest.param((Role.SYSTEM, Role.SYSTEM), id="multiple-systems"),
    ],
)
def test_invalid_system_placement_fails_before_request(
    roles: tuple[Role, ...],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid messages must not reach the transport")

    messages = [Message(role=role, content="Text") for role in roles]
    original = tuple(messages)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)

        with pytest.raises(ValueError, match="one leading system message"):
            model.generate(messages)

        assert not client.is_closed

    assert tuple(messages) == original


def test_duplicate_tool_name_stops_before_execution() -> None:
    body = (
        b'{"status":"requires_action","steps":[{"type":"function_call",'
        b'"id":"call_42","name":"unknown_tool",'
        b'"name":"read_project_readme","arguments":{}}]}'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)
        agent = Agent(model)

        @agent.tool
        def read_project_readme() -> str:
            pytest.fail("A duplicate name reached the tool")

        with pytest.raises(ValueError, match="invalid JSON") as raised:
            agent.run("How do I run this project's tests?")

    assert str(raised.value.__cause__) == "Duplicate key in JSON object"


@pytest.mark.parametrize("thought_count", [0, 1, 2])
@pytest.mark.parametrize(
    ("arguments", "expected_kb"), [({}, 1.0), ({"max_kb": 0.0}, 0.0)]
)
def test_gemini_readme_tool_loop(
    thought_count: int, arguments: dict[str, object], expected_kb: float
) -> None:
    prompt = "How do I run this project's tests?"
    excerpt = "Run uv run --locked pytest"
    requests: list[httpx.Request] = []
    calls: list[float] = []
    thoughts = [
        {"type": "thought", "signature": f"opaque-{i}"} for i in range(thought_count)
    ]
    call = {
        "type": "function_call",
        "id": "call_42",
        "name": "read_project_readme",
        "arguments": arguments,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200, json={"status": "requires_action", "steps": [*thoughts, call]}
            )

        output = json.loads(request.content)["input"][-1]["result"]
        answer = _model_output({"type": "text", "text": output})
        return httpx.Response(200, json={"status": "completed", "steps": [answer]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)
        agent = Agent(model)

        @agent.tool
        def read_project_readme(max_kb: float = 1.0) -> str:
            calls.append(max_kb)
            return excerpt

        result = agent.run(prompt, max_tool_calls=1)

    assert calls == [expected_kb]
    assert result.output == excerpt
    assert len(requests) == 2
    first = json.loads(requests[0].content)
    second = json.loads(requests[1].content)
    assert first["store"] is False and second["store"] is False
    assert second["tools"] == first["tools"]
    assert first["tools"] == [
        {
            "type": "function",
            "name": "read_project_readme",
            "parameters": agent.tool_schema("read_project_readme"),
        }
    ]
    assert first["input"] == [
        {"type": "user_input", "content": [{"type": "text", "text": prompt}]}
    ]
    assert second["input"] == [
        *first["input"],
        *thoughts,
        call,
        {
            "type": "function_result",
            "name": "read_project_readme",
            "call_id": "call_42",
            "result": excerpt,
        },
    ]


def _readme_call(**changes: object) -> dict[str, object]:
    return {
        "type": "function_call",
        "id": "call_42",
        "name": "read_project_readme",
        "arguments": {},
        **changes,
    }


@pytest.mark.parametrize(
    ("steps", "error"),
    [
        ([_readme_call(id=" ")], "non-empty function call id"),
        ([_readme_call(name="")], "non-empty function name"),
        ([_readme_call(name="unknown_tool")], "unadvertised tool"),
        ([_readme_call(arguments="{}")], "arguments must be an object"),
        ([_readme_call(arguments={"max_kb": "1"})], "Invalid argument 'max_kb'"),
        ([_readme_call(), _readme_call(id="call_43")], "one function call"),
        (
            [_readme_call(), _model_output({"type": "text", "text": "Done"})],
            "one function call",
        ),
        (
            [{"type": "thought", "signature": " "}, _readme_call()],
            "Invalid Gemini thought signature",
        ),
    ],
)
def test_invalid_tool_call_stops_before_execution(
    steps: list[dict[str, object]], error: str
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "requires_action", "steps": steps})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)
        agent = Agent(model)

        @agent.tool
        def read_project_readme(max_kb: float = 1.0) -> str:
            pytest.fail("An invalid response reached the README tool")

        with pytest.raises(ValueError, match=error):
            agent.run("How do I run this project's tests?")

    assert len(requests) == 1


def test_shared_gemini_model_keeps_agent_tools_separate() -> None:
    requests: list[httpx.Request] = []
    text = "read_project_readme()"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 2:
            return httpx.Response(
                200, json={"status": "requires_action", "steps": [_readme_call()]}
            )

        answer = _model_output({"type": "text", "text": text})
        return httpx.Response(200, json={"status": "completed", "steps": [answer]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)
        docs = Agent(model)
        releases = Agent(model)

        @docs.tool
        def read_project_readme() -> str:
            pytest.fail("Plain text must not execute a tool")

        @releases.tool
        def read_changelog() -> str:
            pytest.fail("Gemini never requested the changelog")

        assert docs.run("Show the README function call").output == text
        with pytest.raises(ValueError, match="unadvertised tool"):
            releases.run("How do I run this project's tests?")
        assert Agent(model).run("Hello").output == text

    assert len(requests) == 3
    first, second, third = [json.loads(request.content) for request in requests]
    assert [tool["name"] for tool in first["tools"]] == ["read_project_readme"]
    assert [tool["name"] for tool in second["tools"]] == ["read_changelog"]
    assert "tools" not in third


def test_gemini_replays_signed_history_without_rerunning_tool() -> None:
    requests: list[httpx.Request] = []
    calls: list[str] = []
    follow_up = "Is that in the README?"
    tool_steps = [{"type": "thought", "signature": "tool-sig"}, _readme_call()]
    answer_steps = [
        _model_output({"type": "text", "text": "Run "}),
        {"type": "thought", "signature": "answer-sig"},
        _model_output({"type": "text", "text": "uv run --locked pytest"}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200, json={"status": "requires_action", "steps": tool_steps}
            )
        if len(requests) == 2:
            return httpx.Response(
                200, json={"status": "completed", "steps": answer_steps}
            )
        reply = _model_output({"type": "text", "text": "Yes."})
        return httpx.Response(200, json={"status": "completed", "steps": [reply]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = GeminiModel("test-model", api_key="dummy-key", client=client)
        agent = Agent(model)

        @agent.tool
        def read_project_readme() -> str:
            calls.append("read")
            return "Run uv run --locked pytest"

        first = agent.run("How do I run this project's tests?")
        second = agent.run(follow_up, message_history=first.messages)

    assert first.output == "Run uv run --locked pytest"
    assert second.output == "Yes."
    assert calls == ["read"]
    assert len(requests) == 3
    previous = json.loads(requests[1].content)["input"]
    replay = json.loads(requests[2].content)["input"]
    assert previous[1:3] == tool_steps
    assert replay == [
        *previous,
        *answer_steps,
        {"type": "user_input", "content": [{"type": "text", "text": follow_up}]},
    ]


def test_gemini_stream_delivers_first_piece_early() -> None:
    async def scenario() -> None:
        allow_second = asyncio.Event()
        requests: list[httpx.Request] = []

        async def chunks():
            yield b'data: {"event_type":"step.start","index":0,'
            yield (
                b'"step":{"type":"model_output"}}\n\n'
                b'data: {"event_type":"step.delta","index":0,'
                b'"delta":{"type":"text","text":"Payment "}}\n\n'
            )
            await allow_second.wait()
            yield (
                b'data: {"event_type":"step.delta","index":0,'
                b'"delta":{"type":"text","text":"is paid."}}\n\n'
                b'data: {"event_type":"step.stop","index":0}\n\n'
                b'data: {"event_type":"interaction.completed",'
                b'"interaction":{"status":"completed"}}\n\n'
            )

        response = httpx.Response(200, content=chunks())

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return response

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model)
            async with aclosing(agent.stream("Is it paid?")) as stream:
                assert await anext(stream) == "Payment "
                allow_second.set()
                assert await anext(stream) == "is paid."
                assert await anext(stream, None) is None

            assert response.is_closed
            assert not client.is_closed
            assert len(requests) == 1
            assert requests[0].method == "POST"
            assert json.loads(requests[0].content)["stream"] is True

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("read_error", [False, True], ids=["eof", "read-error"])
def test_gemini_stream_interruption_does_not_replay_text(read_error: bool) -> None:
    async def scenario() -> None:
        requests: list[httpx.Request] = []

        async def chunks():
            yield (
                b'data: {"event_type":"step.start","index":0,'
                b'"step":{"type":"model_output"}}\n\n'
                b'data: {"event_type":"step.delta","index":0,'
                b'"delta":{"type":"text","text":"Payment "}}\n\n'
            )
            if read_error:
                raise httpx.ReadError("Connection lost")
            yield b'data: {"event_type":"step.stop","index":0}\n\n'

        response = httpx.Response(200, content=chunks())

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return response

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel(
                "test-model", api_key="dummy-key", client=client, max_retries=2
            )
            agent = AsyncAgent(model)
            async with aclosing(agent.stream("Is it paid?")) as stream:
                assert await anext(stream) == "Payment "
                if read_error:
                    with pytest.raises(httpx.ReadError, match="Connection lost"):
                        await anext(stream)
                else:
                    with pytest.raises(ValueError, match="before interaction"):
                        await anext(stream)

            assert len(requests) == 1
            assert response.is_closed
            assert not client.is_closed

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("cancel", [False, True], ids=["early-close", "cancel"])
def test_gemini_stream_closes_before_queued_run(cancel: bool) -> None:
    async def scenario() -> None:
        submitted = asyncio.Event()
        waiting_for_second = asyncio.Event()
        events: list[str] = []

        class PaymentStream(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                yield (
                    b'data: {"event_type":"step.start","index":0,'
                    b'"step":{"type":"model_output"}}\n\n'
                    b'data: {"event_type":"step.delta","index":0,'
                    b'"delta":{"type":"text","text":"Payment "}}\n\n'
                )
                waiting_for_second.set()
                await asyncio.Event().wait()

            async def aclose(self) -> None:
                events.append("stream closed")

        response = httpx.Response(200, stream=PaymentStream())

        def handler(request: httpx.Request) -> httpx.Response:
            if json.loads(request.content).get("stream"):
                events.append("stream started")
                return response

            events.append("next run started")
            answer = _model_output({"type": "text", "text": "Pending"})
            return httpx.Response(200, json={"status": "completed", "steps": [answer]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model, max_concurrency=1)

            async def next_payment() -> RunResult:
                submitted.set()
                return await agent.run("Is payment pay_456 paid?")

            async with aclosing(agent.stream("Is payment pay_123 paid?")) as stream:
                assert await anext(stream) == "Payment "
                queued = asyncio.create_task(next_payment())
                await submitted.wait()
                assert not queued.done()
                assert events == ["stream started"]

                if cancel:
                    pending = asyncio.create_task(anext(stream))
                    await waiting_for_second.wait()
                    pending.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await pending
                    assert response.is_closed

            assert response.is_closed
            result = await queued
            assert result.output == "Pending"
            assert events == ["stream started", "stream closed", "next run started"]
            assert not client.is_closed

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_gemini_stream_preserves_signed_history_and_does_not_retry_503() -> None:
    requests: list[httpx.Request] = []
    prompt = "Check payment pay_123."
    follow_up = "Is it paid?"
    signed_steps = [
        {"type": "thought", "signature": "payment-sig"},
        _model_output({"type": "text", "text": "Payment found."}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200, json={"status": "completed", "steps": signed_steps}
            )
        return httpx.Response(
            503,
            headers={"Retry-After": "0"},
            stream=httpx.ByteStream(b"Service unavailable"),
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncGeminiModel(
                "test-model", api_key="dummy-key", client=client, max_retries=2
            )
            agent = AsyncAgent(model, system_prompt="Answer payment questions.")
            first = await agent.run(prompt)
            assert first.output == "Payment found."
            assert len(requests) == 1

            stream = agent.stream(follow_up, message_history=first.messages)
            async with aclosing(stream):
                with pytest.raises(httpx.HTTPStatusError) as raised:
                    await anext(stream)

            assert raised.value.response.status_code == 503
            assert raised.value.response.is_closed
            assert not client.is_closed

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))

    assert len(requests) == 2
    request = requests[1]
    assert request.method == "POST"
    assert (
        str(request.url) == "https://generativelanguage.googleapis.com/v1/interactions"
    )
    assert request.headers["x-goog-api-key"] == "dummy-key"
    assert "api-revision" not in request.headers
    assert json.loads(request.content) == {
        "model": "test-model",
        "system_instruction": "Answer payment questions.",
        "store": False,
        "stream": True,
        "input": [
            {"type": "user_input", "content": [{"type": "text", "text": prompt}]},
            *signed_steps,
            {"type": "user_input", "content": [{"type": "text", "text": follow_up}]},
        ],
    }
