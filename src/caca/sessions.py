"""`caca list` and `caca session <id>`: browsing sessions already in caca.db."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

MAX_SUMMARY_CHARS = 120


@dataclass
class SessionListing:
    id: int
    source: str
    project_hint: str | None
    entry_count: int
    updated_at: str | None
    summary: str


def summarize(title: str | None, first_prompt_text: str | None) -> str:
    """A session's title if it has one, else the first line of its first prompt."""
    if title:
        return title
    if first_prompt_text and first_prompt_text.strip():
        first_line = first_prompt_text.strip().splitlines()[0]
        return first_line[:MAX_SUMMARY_CHARS]
    return "(empty session)"


def _first_prompt_text(conn: sqlite3.Connection, session_id: int) -> str | None:
    # isMeta entries are synthetic wrapper messages Claude Code injects around
    # local/slash commands (e.g. a "local-command-caveat" boilerplate notice),
    # not anything the user actually wrote -- skip them for a real summary.
    row = conn.execute(
        """
        SELECT text FROM entries
        WHERE session_id = ? AND kind = 'prompt' AND text IS NOT NULL
          AND COALESCE(json_extract(metadata, '$.isMeta'), 0) = 0
        ORDER BY id LIMIT 1
        """,
        (session_id,),
    ).fetchone()
    if row is None:
        row = conn.execute(
            "SELECT text FROM entries WHERE session_id = ? AND text IS NOT NULL ORDER BY id LIMIT 1",
            (session_id,),
        ).fetchone()
    return row[0] if row else None


def list_sessions(conn: sqlite3.Connection) -> list[SessionListing]:
    """All sessions, most recently updated first, with a brief summary each."""
    rows = conn.execute(
        """
        SELECT sessions.id, sessions.title, sessions.project_hint, sessions.updated_at,
               sources.name AS source,
               (SELECT COUNT(*) FROM entries WHERE entries.session_id = sessions.id) AS entry_count
        FROM sessions JOIN sources ON sources.id = sessions.source_id
        ORDER BY (sessions.updated_at IS NULL), sessions.updated_at DESC, sessions.id DESC
        """
    ).fetchall()

    listings = []
    for row in rows:
        first_prompt = None if row["title"] else _first_prompt_text(conn, row["id"])
        listings.append(
            SessionListing(
                id=row["id"],
                source=row["source"],
                project_hint=row["project_hint"],
                entry_count=row["entry_count"],
                updated_at=row["updated_at"],
                summary=summarize(row["title"], first_prompt),
            )
        )
    return listings


def format_listing(listings: list[SessionListing]) -> str:
    if not listings:
        return "(no sessions)"

    id_width = max(len("ID"), *(len(str(listing.id)) for listing in listings))
    source_width = max(len("SOURCE"), *(len(listing.source) for listing in listings))
    entries_width = max(len("ENTRIES"), *(len(str(listing.entry_count)) for listing in listings))

    lines = [
        f"{'ID'.ljust(id_width)}  {'SOURCE'.ljust(source_width)}  {'ENTRIES'.rjust(entries_width)}  "
        f"{'UPDATED'.ljust(19)}  SUMMARY"
    ]
    for listing in listings:
        updated = (listing.updated_at or "")[:19].ljust(19)
        summary = listing.summary.replace("\n", " ")
        lines.append(
            f"{str(listing.id).ljust(id_width)}  {listing.source.ljust(source_width)}  "
            f"{str(listing.entry_count).rjust(entries_width)}  {updated}  {summary}"
        )
    return "\n".join(lines)


def run_list(db_path: Path) -> list[SessionListing]:
    from . import db as db_module

    conn = db_module.connect(db_path)
    listings = list_sessions(conn)
    print(format_listing(listings))
    return listings
