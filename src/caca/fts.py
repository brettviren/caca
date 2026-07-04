"""FTS5 full-text index over entries.text, kept in sync via triggers.

Uses an external-content FTS5 table so entries stays the single source of
truth; the triggers below are the only thing that ever writes to entries_fts.
"""

from __future__ import annotations

import sqlite3

_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
    text,
    content='entries',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS entries_fts_ai AFTER INSERT ON entries BEGIN
    INSERT INTO entries_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS entries_fts_ad AFTER DELETE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS entries_fts_au AFTER UPDATE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO entries_fts(rowid, text) VALUES (new.id, new.text);
END;
"""


def init_fts(conn: sqlite3.Connection) -> None:
    conn.executescript(_FTS_SCHEMA)
    conn.commit()


def search(conn: sqlite3.Connection, query: str, limit: int = 10) -> list[sqlite3.Row]:
    """Return entries matching a raw FTS5 MATCH expression, best match first (bm25).

    `query` is passed to FTS5's query syntax as-is; building a safely-escaped
    query from arbitrary user search terms is the caller's responsibility
    (see caca.search for the `caca search` command's term-to-query logic).
    """
    return conn.execute(
        """
        SELECT entries.*, bm25(entries_fts) AS rank
        FROM entries_fts
        JOIN entries ON entries.id = entries_fts.rowid
        WHERE entries_fts MATCH ?
        ORDER BY rank
        LIMIT ?
        """,
        (query, limit),
    ).fetchall()
