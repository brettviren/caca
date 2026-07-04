"""Keyword (FTS5) search for `caca search -k/--keyword`."""

from __future__ import annotations

import sqlite3

from .. import fts
from .common import with_session_context


def build_fts_query(terms: tuple[str, ...] | list[str]) -> str:
    """Build a safe FTS5 MATCH expression ANDing each term as a literal phrase.

    Quoting each term as an FTS5 string literal sidesteps FTS5 query syntax,
    so a term containing -, ", or other operator characters can't produce a
    syntax error or be misread as a column filter / NOT / OR operator.
    """
    quoted = [f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms]
    return " AND ".join(quoted)


def search_entries(
    conn: sqlite3.Connection,
    terms: tuple[str, ...] | list[str],
    limit: int = 10,
    kinds: tuple[str, ...] | None = None,
) -> list[dict]:
    """Keyword-search entries, best bm25 match first, with session context attached.

    `kinds`, if given, restricts matches to entries of those entries.kind values.
    """
    if not terms:
        return []
    rows = fts.search(conn, build_fts_query(terms), limit=limit, kinds=kinds)
    return [with_session_context(conn, row, row["rank"]) for row in rows]
