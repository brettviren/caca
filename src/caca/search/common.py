"""Shared helpers for assembling search results, used by both keyword and semantic search."""

from __future__ import annotations

import sqlite3


def with_session_context(conn: sqlite3.Connection, entry_row: sqlite3.Row, rank: float) -> dict:
    session = conn.execute(
        """
        SELECT sessions.external_id, sessions.title, sessions.project_hint, sources.name AS source
        FROM sessions JOIN sources ON sources.id = sessions.source_id
        WHERE sessions.id = ?
        """,
        (entry_row["session_id"],),
    ).fetchone()
    return {
        "entry_id": entry_row["id"],
        "session_id": entry_row["session_id"],
        "kind": entry_row["kind"],
        "role": entry_row["role"],
        "timestamp": entry_row["timestamp"],
        "text": entry_row["text"],
        "raw_json": entry_row["raw_json"],
        "rank": rank,
        "session_external_id": session["external_id"] if session else None,
        "session_title": session["title"] if session else None,
        "project_hint": session["project_hint"] if session else None,
        "source": session["source"] if session else None,
    }
