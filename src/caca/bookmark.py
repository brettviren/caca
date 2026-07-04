"""Shared incremental-ingestion helpers used by both scan and import.

A session's `last_ingested_marker` is a small JSON blob whose shape is
source-specific (e.g. {"line": N} for an append-only Claude Code jsonl file,
{"message_count": N} for a claude.ai conversation) -- callers pass in
whatever new units they parsed from the source and get back only the ones
not already reflected in the stored marker. `content_digest` is a single
opaque string summarizing everything ingested so far for a session, used by
the embedding pipeline to detect when a roll-up embedding needs recomputing.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3


def get_session_row(conn: sqlite3.Connection, source_id: int, external_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM sessions WHERE source_id = ? AND external_id = ?",
        (source_id, external_id),
    ).fetchone()


def get_marker(conn: sqlite3.Connection, session_id: int) -> dict:
    row = conn.execute(
        "SELECT last_ingested_marker FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()
    if row is None or row[0] is None:
        return {}
    return json.loads(row[0])


def new_items(all_items: list, marker_count: int) -> list:
    """Return the suffix of `all_items` not yet covered by a count-based marker.

    Works for any source whose units are stable and append-only (both Claude
    Code jsonl lines and claude.ai chat_messages are append-only in practice),
    so "already ingested" is simply "the first marker_count items".
    """
    return all_items[marker_count:]


def compute_digest(all_texts: list[str]) -> str:
    """A stable digest of a session's full ingested content, for embedding staleness checks."""
    hasher = hashlib.sha256()
    for text in all_texts:
        hasher.update((text or "").encode("utf-8"))
        hasher.update(b"\x00")
    return hasher.hexdigest()


def update_marker(
    conn: sqlite3.Connection,
    session_id: int,
    marker: dict,
    content_digest: str,
) -> None:
    conn.execute(
        "UPDATE sessions SET last_ingested_marker = ?, content_digest = ? WHERE id = ?",
        (json.dumps(marker), content_digest, session_id),
    )
