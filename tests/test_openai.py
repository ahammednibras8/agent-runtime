import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from unittest.mock import patch

import httpx
import pytest

from agent_runtime import Agent, AsyncAgent, RunResult
from agent_runtime.messages import Message, Role, ToolCall
from agent_runtime.providers import _retry
from agent_runtime.providers._openai_stream import parse_stream_event, read_stream_text
from agent_runtime.providers.openai import AsyncOpenAIModel, OpenAIModel
from agent_runtime.usage import TokenUsage


def test_request_translation_and_authentication_failure() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401, json={"error": {"message": "Unauthorized"}})

    messages = [
        Message(role=Role.SYSTEM, content=" Be concise. "),
        Message(role=Role.USER, content="Hello\n"),
        Message(role=Role.ASSISTANT, content=""),
    ]
    original = tuple(messages)

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        timeout=10.0,
    ) as client:
        model = OpenAIModel(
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
    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert request.headers["authorization"] == "Bearer dummy-key"
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content) == {
        "model": "test-model",
        "input": [
            {"role": "system", "content": " Be concise. "},
            {"role": "user", "content": "Hello\n"},
            {"role": "assistant", "content": ""},
        ],
        "store": False,
    }


@pytest.mark.parametrize("status_code", [429, 503, None], ids=["429", "503", "timeout"])
def test_http_failure_propagates_without_retrying(status_code: int | None) -> None:
    attempts = 0
    timeout = httpx.ReadTimeout("Simulated read timeout")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if request.method == "GET":
            return httpx.Response(204)
        attempts += 1
        if status_code is None:
            raise timeout
        return httpx.Response(status_code, content=b"Upstream error")

    with httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0) as client:
        model = OpenAIModel("test-model", api_key="dummy-key", client=client)
        with pytest.raises(httpx.HTTPError) as raised:
            model.generate((Message(role=Role.USER, content="Hi"),))

        if status_code is None:
            assert raised.value is timeout
        else:
            assert isinstance(raised.value, httpx.HTTPStatusError)
            assert raised.value.response.status_code == status_code

        assert client.get("https://example.test/health").status_code == 204

    assert attempts == 1


@pytest.mark.parametrize(
    "status_code", [307, 429, 503, pytest.param(None, id="timeout")]
)
def test_async_http_failure_without_retry(status_code: int | None) -> None:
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
            model = AsyncOpenAIModel("test-model", api_key="dummy-key", client=client)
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


def _assistant_output(*parts: dict[str, object]) -> dict[str, object]:
    return {
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": list(parts),
    }


def test_async_agent_yields_while_waiting_for_openai() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        requests: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            started.set()
            await release.wait()
            output = _assistant_output({"type": "output_text", "text": "Billing"})
            return httpx.Response(200, json={"status": "completed", "output": [output]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model, system_prompt="Route support tickets.")
            pending = asyncio.create_task(agent.run("I was charged twice."))

            await started.wait()
            assert not pending.done()
            release.set()

            result = await pending
            assert result.output == "Billing"
            assert not client.is_closed

        assert len(requests) == 1
        request = requests[0]
        assert request.method == "POST"
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert request.headers["authorization"] == "Bearer dummy-key"
        assert json.loads(request.content) == {
            "model": "test-model",
            "input": [
                {"role": "system", "content": "Route support tickets."},
                {"role": "user", "content": "I was charged twice."},
            ],
            "store": False,
        }

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_async_agent_sends_previous_turn_in_second_request() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        text = "Billing" if len(requests) == 1 else "Both charge dates."
        output = _assistant_output({"type": "output_text", "text": text})
        return httpx.Response(200, json={"status": "completed", "output": [output]})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model, system_prompt="Route support tickets.")
            first = await agent.run("I was charged twice.")
            assert len(requests) == 1
            second = await agent.run(
                "What should I include?", message_history=first.messages
            )
            assert second.output == "Both charge dates."
            assert not client.is_closed

    asyncio.run(scenario())

    assert len(requests) == 2
    assert json.loads(requests[1].content)["input"] == [
        {"role": "system", "content": "Route support tickets."},
        {"role": "user", "content": "I was charged twice."},
        {"role": "assistant", "content": "Billing"},
        {"role": "user", "content": "What should I include?"},
    ]


def test_agent_sends_previous_turn_in_second_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        output = _assistant_output({"type": "output_text", "text": "  Hi\n"})
        return httpx.Response(200, json={"status": "completed", "output": [output]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = OpenAIModel("test-model", api_key="dummy-key", client=client)
        agent = Agent(model, system_prompt="Be concise.")
        first = agent.run("Hello")
        agent.run("Continue", message_history=first.messages)

    assert len(requests) == 2
    assert json.loads(requests[1].content)["input"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "  Hi\n"},
        {"role": "user", "content": "Continue"},
    ]


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        pytest.param(
            [
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Reasoning."}],
                },
                _assistant_output(
                    {"type": "output_text", "text": "  Hello"},
                    {"type": "output_text", "text": ", world"},
                ),
                _assistant_output({"type": "output_text", "text": "!\n"}),
            ],
            "  Hello, world!\n",
            id="ordered-text-after-reasoning",
        ),
        pytest.param(
            [_assistant_output({"type": "output_text", "text": ""})],
            "",
            id="present-empty-text",
        ),
    ],
)
def test_agent_returns_completed_text(output: list[object], expected: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "completed", "output": output})

    with httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0) as client:
        model = OpenAIModel("test-model", api_key="dummy-key", client=client)
        result = Agent(model, system_prompt="Be concise.").run("Hi")
        assert client.get("https://example.test/health").status_code == 200

    assert result == RunResult(
        output=expected,
        messages=(
            Message(role=Role.SYSTEM, content="Be concise."),
            Message(role=Role.USER, content="Hi"),
            Message(role=Role.ASSISTANT, content=expected),
        ),
    )


@pytest.mark.parametrize(
    ("status", "output", "error"),
    [
        ("failed", [], "failed"),
        (
            "incomplete",
            [_assistant_output({"type": "output_text", "text": "partial"})],
            "incomplete",
        ),
        ("completed", [], "no output_text"),
        ("completed", {"type": "message"}, "output must be an array"),
        (
            "completed",
            [_assistant_output({"type": "output_text", "text": 42})],
            "text field must be a string",
        ),
        (
            "completed",
            [
                _assistant_output(
                    {"type": "output_text", "text": "partial"},
                    {"type": "refusal", "refusal": "I can’t help with that."},
                ),
            ],
            "refusal",
        ),
        (
            "completed",
            [
                _assistant_output({"type": "output_text", "text": "partial"}),
                {"type": "function_call", "name": "lookup", "arguments": "{}"},
            ],
            "Unsupported OpenAI output item",
        ),
    ],
)
def test_rejects_unusable_response(status: str, output: object, error: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": status, "output": output})

    with httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0) as client:
        model = OpenAIModel("test-model", api_key="dummy-key", client=client)
        with pytest.raises(ValueError, match=error):
            model.generate((Message(role=Role.USER, content="Hi"),))


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (b"not JSON", "invalid JSON"),
        (b'{"status":"failed","status":"completed","output":[]}', "invalid JSON"),
        (b'{"status":"completed","output":[]}', "no output_text"),
        (
            b'{"status":"completed","output":[{"type":"function_call",'
            b'"call_id":"call_1","name":"refund","arguments":"{}"}]}',
            "unadvertised tool: 'refund'",
        ),
    ],
)
def test_async_agent_rejects_invalid_reply(body: bytes, error: str) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=body)

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel("test-model", api_key="dummy-key", client=client)
            with pytest.raises(ValueError, match=error):
                await AsyncAgent(model).run("I was charged twice.")

    asyncio.run(scenario())
    assert len(requests) == 1


def test_rejects_invalid_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not JSON")

    with httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0) as client:
        model = OpenAIModel("test-model", api_key="dummy-key", client=client)
        with pytest.raises(ValueError, match="invalid JSON"):
            model.generate((Message(role=Role.USER, content="Hi"),))


def test_rejects_multiple_calls_before_execution() -> None:
    output = [
        {
            "type": "function_call",
            "call_id": call_id,
            "name": "read_project_readme",
            "arguments": "{}",
        }
        for call_id in ("call_42", "call_43")
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "completed", "output": output})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = OpenAIModel("test-model", api_key="dummy-key", client=client)
        agent = Agent(model)

        @agent.tool
        def read_project_readme() -> str:
            pytest.fail("Neither call should execute")

        with pytest.raises(ValueError, match="Unsupported OpenAI output item"):
            agent.run("How do I run this project's tests?")


@pytest.mark.parametrize("reasoning_count", [0, 1, 2])
@pytest.mark.parametrize(
    ("arguments", "expected_kb"),
    [("{}", 1.0), ('{"max_kb": 0.0}', 0.0)],
)
def test_openai_readme_tool_loop(
    reasoning_count: int, arguments: str, expected_kb: float
) -> None:
    reasoning: list[dict[str, object]] = [
        {
            "type": "reasoning",
            "summary": [],
            "encrypted_content": f"opaque-{index}",
        }
        for index in range(reasoning_count)
    ]
    prompt = "How do I run this project's tests?"
    excerpt = "Run uv run --locked pytest"
    requests: list[httpx.Request] = []
    calls: list[float] = []
    call = {
        "type": "function_call",
        "call_id": "call_42",
        "name": "read_project_readme",
        "arguments": arguments,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            items = [*reasoning, {"id": "fc_7", **call}]
        else:
            output = json.loads(request.content)["input"][-1]["output"]
            items = [_assistant_output({"type": "output_text", "text": output})]
        return httpx.Response(200, json={"status": "completed", "output": items})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = OpenAIModel("test-model", api_key="dummy-key", client=client)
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
    assert first["tools"] == [
        {
            "type": "function",
            "name": "read_project_readme",
            "parameters": {
                "type": "object",
                "properties": {"max_kb": {"type": "number"}},
                "required": [],
                "additionalProperties": False,
            },
            "strict": False,
        }
    ]
    assert second["tools"] == first["tools"]
    assert first["parallel_tool_calls"] is False
    assert first["store"] is False and second["store"] is False
    assert first["input"] == [{"role": "user", "content": prompt}]
    assert second["input"] == [
        *first["input"],
        *reasoning,
        call,
        {"type": "function_call_output", "call_id": "call_42", "output": excerpt},
    ]


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"call_id": " "}, "non-empty call_id"),
        ({"status": "incomplete"}, "completed OpenAI function call"),
        ({"name": "delete_project"}, "unadvertised tool"),
        ({"arguments": "[]"}, "must be an object"),
        ({"arguments": '{"max_kb": 1, "max_kb": 2}'}, "Duplicate key"),
        ({"arguments": '{"max_kb": NaN}'}, "finite numbers"),
        ({"arguments": '{"max_kb": 1e400}'}, "finite numbers"),
    ],
)
def test_invalid_tool_call_stops_before_execution(
    changes: dict[str, object], error: str
) -> None:
    call = {
        "type": "function_call",
        "call_id": "call_42",
        "name": "read_project_readme",
        "arguments": "{}",
        **changes,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "completed", "output": [call]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = OpenAIModel("test-model", api_key="dummy-key", client=client)
        agent = Agent(model)

        @agent.tool
        def read_project_readme(max_kb: float = 1.0) -> str:
            pytest.fail("An invalid request reached the tool")

        with pytest.raises(ValueError, match=error):
            agent.run("How do I run this project's tests?")


def test_duplicate_tool_name_stops_before_execution() -> None:
    body = (
        b'{"status":"completed","output":[{"type":"function_call",'
        b'"call_id":"call_42","name":"unknown_tool",'
        b'"name":"read_project_readme","arguments":"{}"}]}'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = OpenAIModel("test-model", api_key="dummy-key", client=client)
        agent = Agent(model)

        @agent.tool
        def read_project_readme() -> str:
            pytest.fail("A duplicate name reached the tool")

        with pytest.raises(ValueError, match="invalid JSON") as raised:
            agent.run("How do I run this project's tests?")

    assert str(raised.value.__cause__) == "Duplicate key in JSON object"


def test_shared_model_keeps_text_and_tools_separate() -> None:
    requests: list[httpx.Request] = []
    text = "read_project_readme()"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        item = _assistant_output({"type": "output_text", "text": text})
        return httpx.Response(200, json={"status": "completed", "output": [item]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = OpenAIModel("test-model", api_key="dummy-key", client=client)
        docs = Agent(model)

        @docs.tool
        def read_project_readme() -> str:
            pytest.fail("Plain text must never execute a tool")

        assert docs.run("Show the function call").output == text
        assert Agent(model).run("Hello").output == text

    assert len(requests) == 2
    assert json.loads(requests[0].content)["tools"][0]["name"] == "read_project_readme"
    assert json.loads(requests[1].content) == {
        "model": "test-model",
        "input": [{"role": "user", "content": "Hello"}],
        "store": False,
    }


@pytest.mark.parametrize("reasoning_count", [0, 2])
@pytest.mark.parametrize("fail_follow_up", [False, True], ids=["success", "retry"])
def test_async_openai_payment_lookup(
    reasoning_count: int, fail_follow_up: bool
) -> None:
    requests: list[httpx.Request] = []
    calls: list[str] = []

    reasoning: list[dict[str, object]] = [
        {"type": "reasoning", "summary": [], "encrypted_content": f"opaque-{i}"}
        for i in range(reasoning_count)
    ]

    call = {
        "type": "function_call",
        "name": "lookup_payment",
        "call_id": "call_42",
        "arguments": '{"payment_id": "pay_123"}',
    }
    answer = _assistant_output({"type": "output_text", "text": "Payment is paid."})

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if fail_follow_up and len(requests) == 2:
            return httpx.Response(503, headers={"Retry-After": "10"})

        if len(requests) == 1:
            items = [*reasoning, call]
            usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
        else:
            items = [answer]
            usage = {"input_tokens": 150, "output_tokens": 5, "total_tokens": 155}

        return httpx.Response(
            200, json={"status": "completed", "output": items, "usage": usage}
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel(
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

            result = await agent.run("Is pay_123 paid?", max_tool_calls=1)
            assert result.output == "Payment is paid."
            _, lookup, _, reply = result.messages
            assert isinstance(lookup, ToolCall)
            assert isinstance(reply, Message)
            assert lookup.usage == TokenUsage(100, 10, 110)
            assert reply.usage == TokenUsage(150, 5, 155)
            assert result.usage == TokenUsage(250, 15, 265)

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

    assert first["tools"][0]["name"] == "lookup_payment"
    assert first["tools"][0]["parameters"]["required"] == ["payment_id"]
    assert first["parallel_tool_calls"] is False
    assert first["store"] is False and second["store"] is False
    assert second["tools"] == first["tools"]
    assert second["input"] == [
        {"role": "user", "content": "Is pay_123 paid?"},
        *reasoning,
        call,
        {"type": "function_call_output", "call_id": "call_42", "output": "paid"},
    ]


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("refund_payment", '{"payment_id": "pay_123"}', "unadvertised tool"),
        ("lookup_payment", '{"payment_id": 123}', "Invalid argument 'payment_id'"),
    ],
)
def test_async_openai_rejects_invalid_call(
    name: str, arguments: str, error: str
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        call = {
            "type": "function_call",
            "call_id": "call_42",
            "name": name,
            "arguments": arguments,
        }
        return httpx.Response(200, json={"status": "completed", "output": [call]})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model)

            @agent.tool
            async def lookup_payment(payment_id: str) -> str:
                pytest.fail("Invalid request reached lookup_payment")

            with pytest.raises(ValueError, match=error):
                await agent.run("Is pay_123 paid?", max_tool_calls=1)

    asyncio.run(scenario())
    assert len(requests) == 1


def test_async_openai_stops_before_repeating_lookup() -> None:
    requests: list[httpx.Request] = []
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert len(requests) <= 2
        call = {
            "type": "function_call",
            "call_id": f"call_{len(requests)}",
            "name": "lookup_payment",
            "arguments": '{"payment_id": "pay_123"}',
        }
        return httpx.Response(200, json={"status": "completed", "output": [call]})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model)

            @agent.tool
            async def lookup_payment(payment_id: str) -> str:
                calls.append(payment_id)
                return "paid"

            with pytest.raises(RuntimeError, match="Maximum tool calls exceeded"):
                await agent.run("Is pay_123 paid?", max_tool_calls=1)

    asyncio.run(scenario())
    assert calls == ["pay_123"]
    assert len(requests) == 2
    assert json.loads(requests[1].content)["input"][-1] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "paid",
    }


def test_openai_text_delta_preserves_space_without_completing_reply() -> None:
    piece = parse_stream_event(
        {"type": "response.output_text.delta", "delta": "Payment "}
    )
    assert piece.text == "Payment "
    assert not piece.completed

    part = parse_stream_event({"type": "response.output_text.done", "text": "Payment "})
    assert part.text is None
    assert not part.completed

    end = parse_stream_event({"type": "response.completed"})
    assert end.text is None
    assert end.completed


def test_openai_stream_reads_split_and_combined_events() -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield (
            b"event: response.output_text.delta\n"
            b'data: {"type":"response.output_text.delta","delta":"Pay'
        )
        yield (
            b'ment "}\n\n'
            b'data: {"type":"response.output_text.delta",\n'
            b'data: "delta":"is paid."}\n\n'
            b'data: {"type":"response.completed"}\n\n'
        )

    async def scenario() -> None:
        response = httpx.Response(200, content=chunks())
        try:
            pieces = [piece async for piece in read_stream_text(response)]
            assert pieces == ["Payment ", "is paid."]
        finally:
            await response.aclose()

    asyncio.run(scenario())


def test_openai_stream_delivers_first_piece_before_second_is_available() -> None:
    async def scenario() -> None:
        allow_second = asyncio.Event()
        requests: list[httpx.Request] = []

        async def chunks() -> AsyncIterator[bytes]:
            yield b'data: {"type":"response.output_text.delta","delta":"Payment "}\n\n'
            await allow_second.wait()
            yield (
                b'data: {"type":"response.output_text.delta","delta":"is paid."}\n\n'
                b'data: {"type":"response.output_text.done","text":"Payment is paid."}\n\n'
                b'data: {"type":"response.completed"}\n\n'
            )

        response = httpx.Response(200, content=chunks())

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return response

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model, system_prompt="Answer payment questions.")
            previous = Message(Role.USER, "My payment ID is pay_123.")
            stream = agent.stream("Is it paid?", message_history=[previous])

            async with aclosing(stream):
                assert await anext(stream) == "Payment "
                allow_second.set()
                assert await anext(stream) == "is paid."
                assert await anext(stream, None) is None

            assert response.is_closed
            assert not client.is_closed

        assert len(requests) == 1
        request = requests[0]
        assert request.method == "POST"
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert request.headers["authorization"] == "Bearer dummy-key"
        assert json.loads(request.content) == {
            "model": "test-model",
            "input": [
                {"role": "system", "content": "Answer payment questions."},
                {"role": "user", "content": "My payment ID is pay_123."},
                {"role": "user", "content": "Is it paid?"},
            ],
            "store": False,
            "stream": True,
        }

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("read_error", [False, True], ids=["eof", "read-error"])
def test_openai_stream_interruption_does_not_replay_text(read_error: bool) -> None:
    async def scenario() -> None:
        requests: list[httpx.Request] = []

        async def chunks() -> AsyncIterator[bytes]:
            yield b'data: {"type":"response.output_text.delta","delta":"Payment "}\n\n'
            yield (
                b'data: {"type":"response.output_text.done","text":"Payment "}\n\n'
                b'data: {"type":"response.content_part.done",'
                b'"part":{"type":"output_text","text":"Payment "}}\n\n'
            )
            if read_error:
                raise httpx.ReadError("Connection lost")

        response = httpx.Response(200, content=chunks())

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return response

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel(
                "test-model", api_key="dummy-key", client=client, max_retries=2
            )
            agent = AsyncAgent(model)
            async with aclosing(agent.stream("Is payment pay_123 paid?")) as stream:
                assert await anext(stream) == "Payment "
                if read_error:
                    with pytest.raises(httpx.ReadError, match="Connection lost"):
                        await anext(stream)
                else:
                    with pytest.raises(
                        ValueError, match=r"ended before response\.completed"
                    ):
                        await anext(stream)

            assert len(requests) == 1
            assert response.is_closed
            assert not client.is_closed

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize(
    ("event", "error"),
    [
        (b'{"type":"error","message":"Upstream error"}', "received error"),
        (b'{"type":"response.failed"}', r"received response\.failed"),
        (b'{"type":"response.incomplete"}', r"received response\.incomplete"),
        (b"not JSON", None),
        (b"[]", "must be an object"),
        (b"{}", "event type"),
        (b'{"type":"response.output_text.delta","delta":42}', "must be a string"),
    ],
)
def test_openai_stream_stops_at_bad_event(event: bytes, error: str | None) -> None:
    async def scenario() -> None:
        async def chunks() -> AsyncIterator[bytes]:
            yield b'data: {"type":"response.output_text.delta","delta":"Payment "}\n\n'
            yield b"data: " + event + b"\n\n"
            raise AssertionError("The reader continued past the bad event")

        response = httpx.Response(200, content=chunks())

        async def handler(request: httpx.Request) -> httpx.Response:
            return response

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel("test-model", api_key="dummy-key", client=client)
            agent = AsyncAgent(model)
            async with aclosing(agent.stream("Is payment pay_123 paid?")) as stream:
                assert await anext(stream) == "Payment "
                with pytest.raises(ValueError, match=error):
                    await anext(stream)

            assert response.is_closed
            assert not client.is_closed

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_openai_stream_does_not_retry_503() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            503,
            headers={"Retry-After": "0"},
            stream=httpx.ByteStream(b"Service unavailable"),
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel(
                "test-model", api_key="dummy-key", client=client, max_retries=2
            )
            agent = AsyncAgent(model)
            async with aclosing(agent.stream("Is payment pay_123 paid?")) as stream:
                with pytest.raises(httpx.HTTPStatusError) as raised:
                    await anext(stream)

            assert raised.value.response.status_code == 503
            assert raised.value.response.is_closed
            assert not client.is_closed

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))
    assert len(requests) == 1


@pytest.mark.parametrize("cancel", [False, True], ids=["early-close", "cancel"])
def test_openai_stream_closes_before_queued_run(cancel: bool) -> None:
    async def scenario() -> None:
        submitted = asyncio.Event()
        waiting_for_second = asyncio.Event()
        events: list[str] = []

        class PaymentStream(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                yield b'data: {"type":"response.output_text.delta","delta":"Payment "}\n\n'
                waiting_for_second.set()
                await asyncio.Event().wait()

            async def aclose(self) -> None:
                events.append("stream closed")

        response = httpx.Response(200, stream=PaymentStream())

        async def handler(request: httpx.Request) -> httpx.Response:
            if json.loads(request.content).get("stream"):
                events.append("stream started")
                return response

            events.append("next run started")
            output = _assistant_output({"type": "output_text", "text": "Pending"})
            return httpx.Response(200, json={"status": "completed", "output": [output]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AsyncOpenAIModel("test-model", api_key="dummy-key", client=client)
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
            result = await queued
            assert result.output == "Pending"
            assert events == ["stream started", "stream closed", "next run started"]
            assert not client.is_closed

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))
