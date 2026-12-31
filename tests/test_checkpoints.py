import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from agent_runtime.checkpoints import initialize_db, load_checkpoint, save_checkpoint


def test_latest_checkpoint_survives_reopening(tmp_path: Path) -> None:
    db = tmp_path / "checkpoints.db"

    with closing(sqlite3.connect(db)) as conn:
        initialize_db(conn)
        save_checkpoint(conn, "run-a", 1, {"result": "first"})
        save_checkpoint(conn, "run-a", 2, {"result": "second"})

    with closing(sqlite3.connect(db)) as conn:
        assert load_checkpoint(conn, "run-a") == (2, {"result": "second"})


def test_runs_keep_independent_checkpoints() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        initialize_db(conn)
        save_checkpoint(conn, "a", 1, {})
        save_checkpoint(conn, "b", 1, {"result": "book"})
        save_checkpoint(conn, "a", 2, {"result": "pen"})

        assert load_checkpoint(conn, "a") == (2, {"result": "pen"})
        assert load_checkpoint(conn, "b") == (1, {"result": "book"})


def test_missing_run_differs_from_empty_state() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        initialize_db(conn)
        save_checkpoint(conn, "a", 1, {})

        assert load_checkpoint(conn, "a") == (1, {})
        assert load_checkpoint(conn, "missing") is None


@pytest.mark.parametrize("retry_step", [1, 2])
def test_retry_cannot_replace_completed_step(retry_step: int) -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        initialize_db(conn)
        save_checkpoint(conn, "a", 2, {"result": "original"})
        save_checkpoint(conn, "a", retry_step, {"result": "retry"})

        assert load_checkpoint(conn, "a") == (2, {"result": "original"})
