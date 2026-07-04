"""caca.db: connection management and core schema for caca.db.

Only the normalized core tables (sources, sessions, entries) live here.
FTS5 indexing and sqlite-vec embedding storage are layered on top by
caca.fts and caca.vecstore respectively, each versioned independently
via SCHEMA_VERSION below.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

from . import fts, vecstore

if TYPE_CHECKING:
    from .ingest.model import ParsedEntry

SCHEMA_VERSION = 1

# The vocabulary of entries.kind values -- each one is an "element of a
# session" individually indexed for both FTS (entries_fts) and entry-level
# vector embeddings (embedding_records). Used to build the CHECK constraint
# below and exposed for 'caca search --dump-fields'/-F so they can't drift
# apart from the actual constraint.
ENTRY_KINDS = ("prompt", "thinking", "response", "tool_use", "tool_result", "attachment", "other")

_ENTRY_KIND_LIST = ", ".join(f"'{kind}'" for kind in ENTRY_KINDS)

_CORE_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES sources(id),
    external_id TEXT NOT NULL,
    title TEXT,
    project_hint TEXT,
    created_at TEXT,
    updated_at TEXT,
    raw_locator TEXT,
    last_ingested_marker TEXT,
    content_digest TEXT,
    metadata TEXT,
    UNIQUE (source_id, external_id)
);

CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    source_seq INTEGER NOT NULL DEFAULT 0,
    external_uuid TEXT,
    parent_uuid TEXT,
    seq INTEGER NOT NULL,
    role TEXT,
    kind TEXT NOT NULL CHECK (kind IN ({_ENTRY_KIND_LIST})),
    timestamp TEXT,
    text TEXT,
    metadata TEXT,
    raw_json TEXT,
    -- external_uuid alone is not a safe uniqueness key: some non-message
    -- record types (e.g. Claude Code's file-history-snapshot) intentionally
    -- reuse the uuid of an adjacent message. source_seq (the position of the
    -- raw source record this entry was derived from -- a jsonl line index
    -- for Claude Code, a chat_messages index for claude.ai) is always
    -- unique per session and is what scan/import actually dedup against.
    UNIQUE (session_id, source_seq, seq)
);

CREATE INDEX IF NOT EXISTS idx_entries_session_id ON entries(session_id);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """Open (creating parent dirs and the db file if needed) a caca.db connection."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    _init_core_schema(conn)
    fts.init_fts(conn)
    vecstore.init_registry(conn)
    return conn


def _init_core_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_CORE_SCHEMA)
    (version,) = conn.execute("PRAGMA user_version").fetchone()
    if version == 0:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


def get_or_create_source(conn: sqlite3.Connection, name: str) -> int:
    conn.execute("INSERT OR IGNORE INTO sources (name) VALUES (?)", (name,))
    (source_id,) = conn.execute("SELECT id FROM sources WHERE name = ?", (name,)).fetchone()
    return source_id


def get_source_id(conn: sqlite3.Connection, name: str) -> int | None:
    """Read-only lookup, for dry-run paths that must never write to the db."""
    row = conn.execute("SELECT id FROM sources WHERE name = ?", (name,)).fetchone()
    return row[0] if row else None


def insert_entries(conn: sqlite3.Connection, session_id: int, entries: list["ParsedEntry"]) -> None:
    """Bulk-insert normalized entries for a session; shared by scan and import."""
    conn.executemany(
        """
        INSERT INTO entries
            (session_id, source_seq, external_uuid, parent_uuid, seq, role, kind, timestamp, text, metadata, raw_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                session_id,
                entry.source_seq,
                entry.external_uuid,
                entry.parent_uuid,
                entry.seq,
                entry.role,
                entry.kind,
                entry.timestamp,
                entry.text,
                json.dumps(entry.metadata),
                entry.raw_json,
            )
            for entry in entries
        ],
    )


def session_texts_ordered(conn: sqlite3.Connection, session_id: int) -> list[str]:
    """All of a session's entry texts in insertion (chronological) order."""
    return [
        row[0]
        for row in conn.execute("SELECT text FROM entries WHERE session_id = ? ORDER BY id", (session_id,))
    ]


def get_session(conn: sqlite3.Connection, session_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()


def entries_for_session(conn: sqlite3.Connection, session_id: int) -> list[sqlite3.Row]:
    """A session's entries (id, text) in insertion (chronological) order."""
    return conn.execute(
        "SELECT id, text FROM entries WHERE session_id = ? ORDER BY id", (session_id,)
    ).fetchall()
