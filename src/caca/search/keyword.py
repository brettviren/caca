"""Keyword (FTS5) search for `caca search -k/--keyword`."""

from __future__ import annotations

import sqlite3

from .. import fts


def build_fts_query(terms: tuple[str, ...] | list[str]) -> str:
    """Build a safe FTS5 MATCH expression ANDing each term as a literal phrase.

    Quoting each term as an FTS5 string literal sidesteps FTS5 query syntax,
    so a term containing -, ", or other operator characters can't produce a
    syntax error or be misread as a column filter / NOT / OR operator.
    """
    quoted = [f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms]
    return " AND ".join(quoted)


def search_entries(
    conn: sqlite3.Connection, terms: tuple[str, ...] | list[str], limit: int = 10
) -> list[dict]:
    """Keyword-search entries, best bm25 match first, with session context attached."""
    if not terms:
        return []
    rows = fts.search(conn, build_fts_query(terms), limit=limit)
    return [_with_session_context(conn, row) for row in rows]


def _with_session_context(conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
    session = conn.execute(
        """
        SELECT sessions.external_id, sessions.title, sessions.project_hint, sources.name AS source
        FROM sessions JOIN sources ON sources.id = sessions.source_id
        WHERE sessions.id = ?
        """,
        (row["session_id"],),
    ).fetchone()
    return {
        "entry_id": row["id"],
        "session_id": row["session_id"],
        "kind": row["kind"],
        "role": row["role"],
        "timestamp": row["timestamp"],
        "text": row["text"],
        "rank": row["rank"],
        "session_external_id": session["external_id"] if session else None,
        "session_title": session["title"] if session else None,
        "project_hint": session["project_hint"] if session else None,
        "source": session["source"] if session else None,
    }
