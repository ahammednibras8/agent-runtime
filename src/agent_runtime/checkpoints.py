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
    conn.execute("""
        CREATE TABLE IF NOT EXISTS checkpoint_runs (
            run_id TEXT PRIMARY KEY NOT NULL
        )
    """)


def reserve_run_id(conn: sqlite3.Connection, run_id: str) -> None:
    if not run_id.strip():
        raise ValueError("run_id must be non-empty")

    if conn.in_transaction:
        raise ValueError("checkpoint connection must be idle")

    with conn:
        cursor = conn.execute(
            """
            INSERT INTO checkpoint_runs (run_id)
            SELECT ?
            WHERE NOT EXISTS (SELECT 1 FROM checkpoints WHERE run_id = ?)
            ON CONFLICT(run_id) DO NOTHING
            """,
            (run_id, run_id),
        )
        if cursor.rowcount == 0:
            raise ValueError("run_id already used")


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
