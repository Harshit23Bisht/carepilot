"""Tests for the CarePilot SQLite store."""

from __future__ import annotations

import sqlite3

import pytest

from db import store

STATUSES = ["answered", "refused", "escalated", "insufficient_context", "error"]


def _table_names(db_path) -> set[str]:
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    return {name for (name,) in rows}


def test_init_db_is_idempotent_and_creates_parent(tmp_path) -> None:
    db_path = tmp_path / "nested" / "carepilot.db"

    store.init_db(db_path)
    store.init_db(db_path)

    assert db_path.exists()
    assert {"sessions", "messages", "feedback"} <= _table_names(db_path)


def test_messages_round_trip_for_all_statuses(tmp_path) -> None:
    db_path = tmp_path / "carepilot.db"
    store.init_db(db_path)

    ids = [
        store.log_message(
            session_id="s-1",
            patient_id="p-1",
            role="assistant",
            content=f"answer for {status}",
            status=status,
            latency_ms=index,
            db_path=db_path,
        )
        for index, status in enumerate(STATUSES)
    ]

    history = store.get_history("s-1", db_path=db_path)

    assert [message["id"] for message in history] == ids
    assert [message["status"] for message in history] == STATUSES
    assert [message["content"] for message in history] == [
        f"answer for {status}" for status in STATUSES
    ]
    assert [message["latency_ms"] for message in history] == list(
        range(len(STATUSES))
    )
    assert all(message["session_id"] == "s-1" for message in history)
    assert all(message["role"] == "assistant" for message in history)


def test_session_row_is_reused_and_scoped_per_session(tmp_path) -> None:
    db_path = tmp_path / "carepilot.db"
    store.init_db(db_path)

    store.log_message("s-1", "p-1", "user", "hello", db_path=db_path)
    store.log_message("s-1", "p-1", "assistant", "hi", db_path=db_path)
    store.log_message("s-2", "p-2", "user", "other", db_path=db_path)

    with sqlite3.connect(db_path) as connection:
        sessions = connection.execute(
            "SELECT id, patient_id FROM sessions ORDER BY id"
        ).fetchall()

    assert sessions == [("s-1", "p-1"), ("s-2", "p-2")]
    assert len(store.get_history("s-1", db_path=db_path)) == 2
    assert len(store.get_history("s-2", db_path=db_path)) == 1
    assert store.get_history("missing", db_path=db_path) == []


def test_guard_trace_json_round_trip(tmp_path) -> None:
    db_path = tmp_path / "carepilot.db"
    store.init_db(db_path)
    trace = ["input:emergency:breathing", "output:retry:quote_mismatch"]

    store.log_message(
        "s-1", "p-1", "assistant", "response", status="escalated",
        guard_trace=trace, db_path=db_path,
    )
    store.log_message("s-1", "p-1", "user", "question", db_path=db_path)

    history = store.get_history("s-1", db_path=db_path)

    assert history[0]["guard_trace"] == trace
    assert history[1]["guard_trace"] == []

    with sqlite3.connect(db_path) as connection:
        stored = connection.execute(
            "SELECT guard_trace_json FROM messages WHERE role = 'assistant'"
        ).fetchone()[0]
    assert stored == '["input:emergency:breathing", "output:retry:quote_mismatch"]'


def test_escalated_by_is_preserved(tmp_path) -> None:
    db_path = tmp_path / "carepilot.db"
    store.init_db(db_path)

    store.log_message(
        "s-1", "p-1", "assistant", "rules", status="escalated",
        escalated_by="rules", db_path=db_path,
    )
    store.log_message(
        "s-1", "p-1", "assistant", "model", status="escalated",
        escalated_by="model", db_path=db_path,
    )
    store.log_message("s-1", "p-1", "assistant", "none", db_path=db_path)

    history = store.get_history("s-1", db_path=db_path)

    assert [message["escalated_by"] for message in history] == [
        "rules",
        "model",
        None,
    ]


def test_add_feedback_accepts_known_message(tmp_path) -> None:
    db_path = tmp_path / "carepilot.db"
    store.init_db(db_path)
    message_id = store.log_message(
        "s-1", "p-1", "assistant", "response", status="answered", db_path=db_path
    )

    store.add_feedback(message_id, 5, "helpful", db_path=db_path)
    store.add_feedback(message_id, 2, db_path=db_path)

    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            "SELECT rating, comment FROM feedback ORDER BY rowid"
        ).fetchall()

    assert rows == [(5, "helpful"), (2, None)]


def test_add_feedback_enforces_foreign_key(tmp_path) -> None:
    db_path = tmp_path / "carepilot.db"
    store.init_db(db_path)

    with pytest.raises(sqlite3.IntegrityError):
        store.add_feedback("does-not-exist", 4, db_path=db_path)

    with sqlite3.connect(db_path) as connection:
        count = connection.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    assert count == 0


def test_message_requires_existing_session_with_foreign_keys_on(tmp_path) -> None:
    db_path = tmp_path / "carepilot.db"
    store.init_db(db_path)

    with sqlite3.connect(db_path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO messages (id, session_id, role, content, created_at) "
                "VALUES ('m-1', 'ghost', 'user', 'hi', '2026-01-01T00:00:00+00:00')"
            )
