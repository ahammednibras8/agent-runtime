import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import pytest

from agent_runtime import Agent, ToolCallLimitError
from agent_runtime.checkpoint_codec import decode_history, encode_history
from agent_runtime.checkpoints import (
    CheckpointConfig,
    initialize_db,
    load_checkpoint,
    save_checkpoint,
)
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult
from agent_runtime.models import MockModel
from agent_runtime.usage import TokenUsage


def test_payment_committed_before_follow_up(tmp_path: Path) -> None:
    db = tmp_path / "payments.db"
    prompt = "Is pay_123 paid?"
    user = Message(Role.USER, prompt)
    call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_123"})
    expected = (user, call, ToolResult("call_1", "paid"))

    class PaymentModel:
        def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
            if tuple(messages) == (user,):
                return call

            assert tuple(messages) == expected
            with closing(sqlite3.connect(db)) as reader:
                saved = load_checkpoint(reader, "run-1")
                assert saved is not None
                step, state = saved
                assert step == 1
                assert decode_history(state) == expected

            raise RuntimeError("follow-up failed")

    agent = Agent(PaymentModel())

    lookups: list[str] = []

    @agent.tool
    def lookup_payment(payment_id: str) -> str:
        lookups.append(payment_id)
        return {"pay_123": "paid"}[payment_id]

    with closing(sqlite3.connect(db)) as writer:
        initialize_db(writer)
        config = CheckpointConfig(writer, "run-1")
        with pytest.raises(RuntimeError, match="follow-up failed"):
            agent.run(prompt, checkpoint=config)

    requests: list[tuple[ConversationItem, ...]] = []

    class RestartModel:
        def generate(self, messages: Sequence[ConversationItem]) -> Message:
            requests.append(tuple(messages))
            return Message(Role.ASSISTANT, "Payment received.")

    restarted = Agent(RestartModel())
    restarted.tool(lookup_payment)
    with closing(sqlite3.connect(db)) as reader:
        result = restarted.resume(CheckpointConfig(reader, "run-1"))

    assert requests == [expected]
    assert lookups == ["pay_123"]
    assert result.output == "Payment received."

    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE orders (id INTEGER)")
        conn.execute("INSERT INTO orders VALUES (1)")
        model = MockModel("unexpected")

        with pytest.raises(ValueError, match="connection must be idle"):
            Agent(model).resume(CheckpointConfig(conn, "run-1"))

        assert model.requests == []
        assert conn.in_transaction
        conn.rollback()
        assert conn.execute("SELECT id FROM orders").fetchall() == []


def test_run_id_reserved_before_first_request(tmp_path: Path) -> None:
    db = tmp_path / "runs.db"
    other = MockModel("unexpected")

    class FirstModel:
        def generate(self, messages: Sequence[ConversationItem]) -> Message:
            with closing(sqlite3.connect(db, timeout=0)) as second:
                with pytest.raises(ValueError, match="run_id already used"):
                    Agent(other).run("Again", checkpoint=CheckpointConfig(second, "r1"))
            return Message(Role.ASSISTANT, "Done")

    with closing(sqlite3.connect(db)) as first:
        initialize_db(first)
        Agent(FirstModel()).run("Hello", checkpoint=CheckpointConfig(first, "r1"))
        assert load_checkpoint(first, "r1") is None

    assert other.requests == []


def test_reservation_preserves_pending_writes() -> None:
    model = MockModel("unexpected")
    with closing(sqlite3.connect(":memory:")) as conn:
        initialize_db(conn)
        conn.execute("CREATE TABLE orders (id INTEGER)")
        conn.execute("INSERT INTO orders VALUES (1)")

        with pytest.raises(ValueError, match="connection must be idle"):
            Agent(model).run("Hello", checkpoint=CheckpointConfig(conn, "r1"))

        assert conn.in_transaction
        assert conn.execute("SELECT id FROM orders").fetchall() == [(1,)]
        assert model.requests == []


type Snapshot = tuple[int, tuple[ConversationItem, ...]] | None


def test_failed_lookup_preserves_last_checkpoint(tmp_path: Path) -> None:
    db = tmp_path / "payments.db"
    history = (
        Message(Role.USER, "Check A"),
        ToolCall("old", "lookup_payment", {"payment_id": "A"}),
        ToolResult("old", "paid"),
        Message(Role.ASSISTANT, "A is paid."),
    )
    prompt = "Check B, C and D"
    first = ToolCall("b", "lookup_payment", {"payment_id": "B"})
    second = ToolCall("c", "lookup_payment", {"payment_id": "C"})
    failed = ToolCall("d", "lookup_payment", {"payment_id": "D"})
    step1 = history + (Message(Role.USER, prompt), first, ToolResult("b", "paid"))
    step2 = step1 + (second, ToolResult("c", "pending"))
    replies = iter((first, second, failed))
    attempts: list[str] = []

    def read_checkpoint() -> Snapshot:
        with closing(sqlite3.connect(db)) as reader:
            saved = load_checkpoint(reader, "r1")
            if saved is None:
                return None
            step, state = saved
            return step, decode_history(state)

    observed: list[Snapshot] = []

    class PaymentModel:
        def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
            observed.append(read_checkpoint())
            return next(replies)

    agent = Agent(PaymentModel())

    @agent.tool
    def lookup_payment(payment_id: str) -> str:
        attempts.append(payment_id)
        if payment_id == "D":
            raise TimeoutError("lookup failed")
        return {"B": "paid", "C": "pending"}[payment_id]

    with closing(sqlite3.connect(db)) as writer:
        initialize_db(writer)
        config = CheckpointConfig(writer, "r1")
        with pytest.raises(TimeoutError, match="lookup failed"):
            agent.run(prompt, message_history=history, checkpoint=config)

    assert observed == [None, (1, step1), (2, step2)]
    assert attempts == ["B", "C", "D"]
    assert read_checkpoint() == (2, step2)


@pytest.mark.parametrize(
    ("second_result", "error", "match"),
    [
        pytest.param(object(), ValueError, "round-trip through JSON", id="encode"),
        pytest.param("pending", sqlite3.IntegrityError, "write blocked", id="save"),
    ],
)
def test_checkpoint_failure_stops_run(
    tmp_path: Path, second_result: object, error: type[Exception], match: str
) -> None:
    db = tmp_path / "payments.db"
    prompt = "Check A and B"
    first = ToolCall("a", "lookup_payment", {"payment_id": "A"})
    second = ToolCall("b", "lookup_payment", {"payment_id": "B"})
    replies = iter((first, second))
    events: list[str] = []

    class PaymentModel:
        def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
            events.append("model")
            return next(replies)

    agent = Agent(PaymentModel())

    @agent.tool
    def lookup_payment(payment_id: str) -> object:
        events.append(payment_id)
        return "paid" if payment_id == "A" else second_result

    with closing(sqlite3.connect(db)) as writer:
        initialize_db(writer)
        writer.execute("""
            CREATE TEMP TRIGGER block_step_two
            AFTER UPDATE ON checkpoints WHEN NEW.step = 2
            BEGIN
                SELECT RAISE(ABORT, 'write blocked');
            END
        """)
        config = CheckpointConfig(writer, "r1")
        with pytest.raises(error, match=match):
            agent.run(prompt, checkpoint=config)

    assert events == ["model", "A", "model", "B"]
    with closing(sqlite3.connect(db)) as reader:
        saved = load_checkpoint(reader, "r1")
        assert saved is not None
        step, state = saved
        assert step == 1
        assert decode_history(state) == (
            Message(Role.USER, prompt),
            first,
            ToolResult("a", "paid"),
        )


def test_run_without_checkpoint_preserves_non_json_result() -> None:
    prompt = "Check payment A"
    user = Message(Role.USER, prompt)
    call = ToolCall("a", "lookup_payment", {"payment_id": "A"})
    receipt = object()
    expected = (user, call, ToolResult("a", receipt))
    answer = Message(Role.ASSISTANT, "Receipt found.")

    class PaymentModel:
        def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
            if tuple(messages) == (user,):
                return call
            assert tuple(messages) == expected
            return answer

    agent = Agent(PaymentModel())

    @agent.tool
    def lookup_payment(payment_id: str) -> object:
        assert payment_id == "A"
        return receipt

    result = agent.run(prompt)

    assert result.output == "Receipt found."
    assert result.messages == expected + (answer,)


def test_resume_counts_saved_calls_toward_limit(tmp_path: Path) -> None:
    db = tmp_path / "payments.db"
    step1 = (
        Message(Role.USER, "Check A"),
        ToolCall("a", "lookup_payment", {"payment_id": "A"}),
        ToolResult("a", "paid"),
        Message(Role.ASSISTANT, "A is paid."),
        Message(Role.USER, "Check B, C and D"),
        ToolCall("b", "lookup_payment", {"payment_id": "B"}),
        ToolResult("b", "paid"),
    )
    second = ToolCall("c", "lookup_payment", {"payment_id": "C"})
    blocked = ToolCall("d", "lookup_payment", {"payment_id": "D"})
    replies = iter((second, blocked))
    attempts: list[str] = []

    class PaymentModel:
        def generate(self, messages: Sequence[ConversationItem]) -> ToolCall:
            return next(replies)

    agent = Agent(PaymentModel())

    @agent.tool
    def lookup_payment(payment_id: str) -> str:
        attempts.append(payment_id)
        return "pending"

    with closing(sqlite3.connect(db)) as conn:
        initialize_db(conn)
        save_checkpoint(conn, "r1", 1, encode_history(step1))
        with pytest.raises(ToolCallLimitError):
            agent.resume(CheckpointConfig(conn, "r1"), max_tool_calls=2)

    assert attempts == ["C"]
    with closing(sqlite3.connect(db)) as reader:
        saved = load_checkpoint(reader, "r1")
        assert saved is not None
        step, state = saved
        assert step == 2
        assert decode_history(state) == step1 + (second, ToolResult("c", "pending"))


_USER = Message(Role.USER, "Check A")
_CALL = ToolCall("a", "lookup_payment", {"payment_id": "A"})
_RESULT = ToolResult("a", "paid")
_CURRENT = (
    Message(Role.USER, "Check B"),
    ToolCall("b", "lookup_payment", {"payment_id": "B"}),
    ToolResult("b", "paid"),
)
_LATE_SYSTEM = (Message(Role.USER, "Hi"), Message(Role.SYSTEM, "Too late"))


@pytest.mark.parametrize(
    ("step", "history", "error"),
    [
        (None, (), "Checkpoint not found"),
        (0, (_USER, _CALL, _RESULT), "Invalid checkpoint step"),
        (2, (_USER, _CALL, _RESULT), "Invalid checkpoint step"),
        (1, (_RESULT, _CALL, _RESULT), "Missing checkpoint prompt"),
        (1, (_USER, _CALL, ToolResult("b", "paid")), "Invalid checkpoint tool pair"),
        (1, (*_LATE_SYSTEM, _USER, _CALL, _RESULT), "one leading system message"),
        (1, (_RESULT, *_CURRENT), "Invalid checkpoint tool pair"),
        (1, (_USER, _CALL, *_CURRENT), "Invalid checkpoint tool pair"),
        (
            1,
            (_USER, _CALL, ToolResult("b", "paid"), *_CURRENT),
            "Invalid checkpoint tool pair",
        ),
    ],
)
def test_resume_rejects_invalid_checkpoint_before_work(
    step: int | None, history: tuple[ConversationItem, ...], error: str
) -> None:
    model = MockModel("unexpected")
    agent = Agent(model)
    attempts: list[str] = []

    @agent.tool
    def lookup_payment(payment_id: str) -> str:
        attempts.append(payment_id)
        return "paid"

    with closing(sqlite3.connect(":memory:")) as conn:
        initialize_db(conn)
        if step is not None:
            save_checkpoint(conn, "r1", step, encode_history(history))
        with pytest.raises(ValueError, match=error):
            agent.resume(CheckpointConfig(conn, "r1"))

    assert model.requests == []
    assert attempts == []


@pytest.mark.parametrize("saved_usage", [TokenUsage(100, 10, 110), None])
def test_resume_counts_only_new_replies(saved_usage: TokenUsage | None) -> None:
    history = (
        Message(Role.USER, "Check A and B"),
        ToolCall("a", "lookup_payment", {"payment_id": "A"}, usage=saved_usage),
        ToolResult("a", "paid"),
    )
    second = ToolCall(
        "b", "lookup_payment", {"payment_id": "B"}, usage=TokenUsage(150, 5, 155)
    )
    answer = Message(Role.ASSISTANT, "B is pending.", usage=TokenUsage(200, 8, 210))
    replies = iter((second, answer))

    class PaymentModel:
        def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
            return next(replies)

    agent = Agent(PaymentModel())

    @agent.tool
    def lookup_payment(payment_id: str) -> str:
        return {"B": "pending"}[payment_id]

    with closing(sqlite3.connect(":memory:")) as conn:
        initialize_db(conn)
        save_checkpoint(conn, "r1", 1, encode_history(history))
        result = agent.resume(CheckpointConfig(conn, "r1"))

    restored = result.messages[1]
    assert isinstance(restored, ToolCall)
    assert restored.usage == saved_usage
    assert result.usage == TokenUsage(350, 13, 365)
