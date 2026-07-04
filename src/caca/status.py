"""`caca status`: summary counts of what caca.db currently holds."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Status:
    db_path: Path
    db_size_bytes: int
    total_sessions: int
    sessions_by_source: dict[str, int]
    total_entries: int
    entries_by_kind: dict[str, int]
    embeddings_by_model: list[dict] = field(default_factory=list)


def get_status(conn: sqlite3.Connection, db_path: Path) -> Status:
    total_sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    sessions_by_source = dict(
        conn.execute(
            """
            SELECT sources.name, COUNT(*)
            FROM sessions JOIN sources ON sources.id = sessions.source_id
            GROUP BY sources.name
            """
        ).fetchall()
    )
    total_entries = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
    entries_by_kind = dict(conn.execute("SELECT kind, COUNT(*) FROM entries GROUP BY kind").fetchall())
    embeddings_by_model = [
        {
            "library": row[0],
            "model_name": row[1],
            "dimension": row[2],
            "target_type": row[3],
            "count": row[4],
        }
        for row in conn.execute(
            """
            SELECT embedding_models.library, embedding_models.model_name, embedding_models.dimension,
                   embedding_records.target_type, COUNT(*)
            FROM embedding_records
            JOIN embedding_models ON embedding_models.id = embedding_records.model_id
            GROUP BY embedding_models.id, embedding_records.target_type
            ORDER BY embedding_models.id, embedding_records.target_type
            """
        ).fetchall()
    ]
    db_size_bytes = db_path.stat().st_size if db_path.exists() else 0

    return Status(
        db_path=db_path,
        db_size_bytes=db_size_bytes,
        total_sessions=total_sessions,
        sessions_by_source=sessions_by_source,
        total_entries=total_entries,
        entries_by_kind=entries_by_kind,
        embeddings_by_model=embeddings_by_model,
    )


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.0f}{unit}" if unit == "B" else f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TB"


def format_status(status: Status) -> str:
    lines = [f"Database: {status.db_path} ({_format_size(status.db_size_bytes)})", ""]

    lines.append(f"Sessions: {status.total_sessions}")
    for source, count in sorted(status.sessions_by_source.items()):
        lines.append(f"  {source}: {count}")
    lines.append("")

    lines.append(f"Entries: {status.total_entries}")
    for kind, count in sorted(status.entries_by_kind.items()):
        lines.append(f"  {kind}: {count}")
    lines.append("")

    if status.embeddings_by_model:
        lines.append("Embeddings:")
        for row in status.embeddings_by_model:
            lines.append(
                f"  {row['library']}/{row['model_name']} ({row['dimension']}d) {row['target_type']}: {row['count']}"
            )
    else:
        lines.append("Embeddings: none")

    return "\n".join(lines)


def run_status(db_path: Path) -> Status:
    from . import db as db_module

    conn = db_module.connect(db_path)
    status = get_status(conn, db_path)
    print(format_status(status))
    return status
