import json
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx
import pytest

from agent_runtime import Agent
from agent_runtime.checkpoint_codec import decode_history, encode_history
from agent_runtime.checkpoints import (
    CheckpointConfig,
    initialize_db,
    load_checkpoint,
    save_checkpoint,
)
from agent_runtime.providers.gemini import GeminiModel
from agent_runtime.providers.openai import OpenAIModel


def _reply(provider: str, first: bool) -> dict[str, object]:
    call = {"type": "function_call", "name": "lookup_payment"}
    args = {"payment_id": "pay_42"}

    if provider == "openai":
        if first:
            output = [
                {"type": "reasoning", "encrypted_content": "opaque-a"},
                {**call, "call_id": "call_1", "arguments": json.dumps(args)},
            ]
        else:
            output = [
                {
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Paid."}],
                }
            ]
        return {"status": "completed", "output": output}

    if first:
        return {
            "status": "requires_action",
            "steps": [
                {"type": "thought", "signature": "tool-sig"},
                {**call, "id": "call_1", "arguments": args},
            ],
        }
    return {
        "status": "completed",
        "steps": [
            {"type": "thought", "signature": "answer-sig"},
            {"type": "model_output", "content": [{"type": "text", "text": "Paid."}]},
        ],
    }


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_checkpoint_replay(tmp_path: Path, provider: str) -> None:
    requests: list[bytes] = []
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        return httpx.Response(200, json=_reply(provider, first=len(requests) == 1))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model_type = OpenAIModel if provider == "openai" else GeminiModel
        agent = Agent(model_type("test", api_key="dummy", client=client))

        @agent.tool
        def lookup_payment(payment_id: str) -> str:
            calls.append(payment_id)
            return "paid"

        original = agent.run("Was pay_42 paid?").messages
        assert len(requests) == 2
        assert calls == ["pay_42"]

        db = tmp_path / "checkpoints.db"
        with closing(sqlite3.connect(db)) as conn:
            initialize_db(conn)
            save_checkpoint(conn, "run-a", 1, encode_history(original))

        with closing(sqlite3.connect(db)) as conn:
            loaded = load_checkpoint(conn, "run-a")
            assert loaded is not None
            step, state = loaded
            restored = decode_history(state)

        assert step == 1
        assert restored == original
        assert len(requests) == 2
        assert calls == ["pay_42"]

        for history in (original, restored):
            agent.run("Confirm the status.", message_history=history)

    assert len(requests) == 4
    assert calls == ["pay_42"]
    assert json.loads(requests[2]) == json.loads(requests[3])
    if provider == "openai":
        assert b"opaque-a" in requests[3]
    else:
        assert b"tool-sig" in requests[3]
        assert b"answer-sig" in requests[3]


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_resume_replays_interrupted_request(tmp_path: Path, provider: str) -> None:
    db = tmp_path / "resume.db"
    requests: list[bytes] = []
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        if len(requests) == 2:
            raise httpx.ReadTimeout("follow-up interrupted", request=request)
        return httpx.Response(200, json=_reply(provider, first=len(requests) == 1))

    def lookup_payment(payment_id: str) -> str:
        calls.append(payment_id)
        return "paid"

    model_type = OpenAIModel if provider == "openai" else GeminiModel
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        agent = Agent(model_type("test", api_key="dummy", client=client))
        agent.tool(lookup_payment)
        with closing(sqlite3.connect(db)) as conn:
            initialize_db(conn)
            with pytest.raises(httpx.ReadTimeout, match="follow-up interrupted"):
                agent.run("Was pay_42 paid?", checkpoint=CheckpointConfig(conn, "r1"))

    assert calls == ["pay_42"]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        restarted = Agent(model_type("test", api_key="dummy", client=client))
        restarted.tool(lookup_payment)
        with closing(sqlite3.connect(db)) as conn:
            result = restarted.resume(CheckpointConfig(conn, "r1"))

    assert len(requests) == 3
    resumed = json.loads(requests[2])
    assert resumed == json.loads(requests[1])
    items = resumed["input"]
    if provider == "openai":
        assert items[1] == {"type": "reasoning", "encrypted_content": "opaque-a"}
        assert items[-1]["output"] == "paid"
    else:
        assert items[1] == {"type": "thought", "signature": "tool-sig"}
        assert items[-1]["result"] == "paid"
    assert calls == ["pay_42"]
    assert result.output == "Paid."
