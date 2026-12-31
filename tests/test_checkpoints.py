import sqlite3
from contextlib import closing
from pathlib import Path

from agent_runtime.checkpoints import initialize_db, load_checkpoint, save_checkpoint


def test_latest_checkpoint_survives_reopening(tmp_path: Path) -> None:
    db = tmp_path / "checkpoints.db"

    with closing(sqlite3.connect(db)) as conn:
        initialize_db(conn)
        save_checkpoint(conn, "run-a", 1, {"result": "first"})
        save_checkpoint(conn, "run-a", 2, {"result": "second"})

    with closing(sqlite3.connect(db)) as conn:
        assert load_checkpoint(conn, "run-a") == (2, {"result": "second"})
