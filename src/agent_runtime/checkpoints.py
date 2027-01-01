import json
import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckpointConfig:
    conn: sqlite3.Connection
    run_id: str


def initialize_db(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS checkpoints (
            run_id TEXT PRIMARY KEY NOT NULL,
            step INTEGER NOT NULL,
            state_json TEXT NOT NULL
        )
    """)


def save_checkpoint(
    conn: sqlite3.Connection,
    run_id: str,
    step: int,
    state: dict[str, object],
) -> None:
    state_json = json.dumps(state, allow_nan=False)

    with conn:
        conn.execute(
            """
            INSERT INTO checkpoints (run_id, step, state_json)
            VALUES (?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                step = excluded.step,
                state_json = excluded.state_json
            WHERE excluded.step > checkpoints.step
            """,
            (run_id, step, state_json),
        )


def load_checkpoint(
    conn: sqlite3.Connection,
    run_id: str,
) -> tuple[int, dict[str, object]] | None:
    row = conn.execute(
        "SELECT step, state_json FROM checkpoints WHERE run_id = ?",
        (run_id,),
    ).fetchone()

    if row is None:
        return None

    step, state_json = row
    return step, json.loads(state_json)
