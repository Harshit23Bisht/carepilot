"""SQLite persistence for CarePilot sessions, messages and feedback."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import config
from schemas import Status

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    status TEXT,
    guard_trace_json TEXT,
    escalated_by TEXT,
    latency_ms INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    message_id TEXT NOT NULL REFERENCES messages(id),
    rating INTEGER NOT NULL,
    comment TEXT,
    created_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    """UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    """Open a connection with the parent directory created and FKs enforced."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db(db_path: Path = config.DB_PATH) -> None:
    """Create the schema if it does not exist yet (idempotent)."""
    with closing(_connect(db_path)) as connection, connection:
        connection.executescript(SCHEMA)


def log_message(
    session_id: str,
    patient_id: str,
    role: str,
    content: str,
    status: Status | None = None,
    guard_trace: list[str] | None = None,
    escalated_by: Literal["rules", "model"] | None = None,
    latency_ms: int | None = None,
    db_path: Path = config.DB_PATH,
) -> str:
    """Persist one message, creating its session row first if needed."""
    message_id = str(uuid.uuid4())
    created_at = _utc_now()
    trace_json = json.dumps(guard_trace) if guard_trace is not None else None

    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT OR IGNORE INTO sessions (id, patient_id, created_at) "
            "VALUES (?, ?, ?)",
            (session_id, patient_id, created_at),
        )
        connection.execute(
            "INSERT INTO messages (id, session_id, role, content, status, "
            "guard_trace_json, escalated_by, latency_ms, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                message_id,
                session_id,
                role,
                content,
                status,
                trace_json,
                escalated_by,
                latency_ms,
                created_at,
            ),
        )
    return message_id


def add_feedback(
    message_id: str,
    rating: int,
    comment: str | None = None,
    db_path: Path = config.DB_PATH,
) -> None:
    """Record feedback for an existing message; unknown ids raise IntegrityError."""
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO feedback (message_id, rating, comment, created_at) "
            "VALUES (?, ?, ?, ?)",
            (message_id, rating, comment, _utc_now()),
        )


def get_history(
    session_id: str, db_path: Path = config.DB_PATH
) -> list[dict]:
    """Return the session's messages in chronological order."""
    with closing(_connect(db_path)) as connection, connection:
        rows = connection.execute(
            "SELECT id, session_id, role, content, status, guard_trace_json, "
            "escalated_by, latency_ms, created_at "
            "FROM messages WHERE session_id = ? "
            "ORDER BY created_at ASC, rowid ASC",
            (session_id,),
        ).fetchall()

    history: list[dict] = []
    for row in rows:
        message = dict(row)
        raw_trace = message.pop("guard_trace_json")
        message["guard_trace"] = json.loads(raw_trace) if raw_trace else []
        history.append(message)
    return history
