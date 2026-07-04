"""`caca list` and `caca session <id>`: browsing sessions already in caca.db."""

from __future__ import annotations

import json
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


def get_session_detail(conn: sqlite3.Connection, session_id: int) -> dict | None:
    """A session's full metadata plus all of its entries, in chronological order."""
    from .search.common import with_session_context

    session_row = conn.execute(
        """
        SELECT sessions.*, sources.name AS source
        FROM sessions JOIN sources ON sources.id = sessions.source_id
        WHERE sessions.id = ?
        """,
        (session_id,),
    ).fetchone()
    if session_row is None:
        return None

    entry_rows = conn.execute(
        "SELECT * FROM entries WHERE session_id = ? ORDER BY id", (session_id,)
    ).fetchall()
    entries = [with_session_context(conn, row, rank=None) for row in entry_rows]

    return {
        "id": session_row["id"],
        "source": session_row["source"],
        "external_id": session_row["external_id"],
        "title": session_row["title"],
        "project_hint": session_row["project_hint"],
        "created_at": session_row["created_at"],
        "updated_at": session_row["updated_at"],
        "entries": entries,
    }


def format_session_detail(detail: dict, output_format: str) -> str:
    from .search import output as search_output

    if output_format == "json":
        record = {key: value for key, value in detail.items() if key != "entries"}
        record["entries"] = json.loads(search_output.format_json(detail["entries"]))
        return json.dumps(record, indent=2)

    header = "\n".join(
        [
            f"Session {detail['id']} ({detail['source']})",
            f"  external_id: {detail['external_id']}",
            f"  title:      {detail['title'] or '(none)'}",
            f"  project:    {detail['project_hint'] or '(none)'}",
            f"  created_at: {detail['created_at'] or '(unknown)'}",
            f"  updated_at: {detail['updated_at'] or '(unknown)'}",
            f"  entries:    {len(detail['entries'])}",
        ]
    )
    return f"{header}\n\n{search_output.format_summary(detail['entries'])}"


def run_session(
    db_path: Path, session_id: int, *, output_format: str = "summary", output_sink: str = "-"
) -> dict | None:
    from . import db as db_module
    from .search import output as search_output

    conn = db_module.connect(db_path)
    detail = get_session_detail(conn, session_id)
    if detail is None:
        return None
    search_output.write_output(format_session_detail(detail, output_format), output_sink)
    return detail
