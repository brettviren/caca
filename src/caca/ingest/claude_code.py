"""Ingestion of local Claude Code session histories (`caca scan`)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from .. import bookmark, db, embeddings
from ..embeddings import rollup

DEFAULT_PROJECTS_ROOT = Path.home() / ".claude" / "projects"
SOURCE_NAME = "claude-code"


@dataclass
class DiscoveredSession:
    path: Path
    project_slug: str
    session_uuid: str


def discover_sessions(root: Path | None = None) -> list[DiscoveredSession]:
    """Enumerate Claude Code session jsonl files under `root` (~/.claude/projects by default)."""
    root = root if root is not None else DEFAULT_PROJECTS_ROOT
    if not root.is_dir():
        return []
    return [
        DiscoveredSession(path=path, project_slug=path.parent.name, session_uuid=path.stem)
        for path in sorted(root.glob("*/*.jsonl"))
    ]


def read_lines(path: Path) -> list[str]:
    """Raw jsonl lines of a session file, one per record (append-only)."""
    return path.read_text().splitlines()


@dataclass
class ParsedEntry:
    source_seq: int
    external_uuid: str
    parent_uuid: str | None
    seq: int
    role: str | None
    kind: str
    timestamp: str | None
    text: str | None
    metadata: dict = field(default_factory=dict)
    raw_json: str = ""


@dataclass
class ParsedSession:
    title: str | None = None
    project_hint: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


def parse_lines(lines: list[str], start_index: int = 0) -> tuple[ParsedSession, list[ParsedEntry]]:
    """Parse jsonl lines into session metadata + normalized entries.

    `start_index` should be the position of `lines[0]` within the full file
    (nonzero when parsing only a newly-appended suffix), so synthesized
    external_uuid fallbacks stay stable across incremental scans.
    """
    session = ParsedSession()
    entries: list[ParsedEntry] = []
    for offset, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        entries.extend(_parse_record(record, start_index + offset))
        _update_session(session, record)
    return session, entries


def _update_session(session: ParsedSession, record: dict) -> None:
    if record.get("type") == "ai-title":
        session.title = record.get("aiTitle")
    cwd = record.get("cwd")
    if cwd and not session.project_hint:
        session.project_hint = cwd
    timestamp = record.get("timestamp")
    if timestamp:
        if session.created_at is None:
            session.created_at = timestamp
        session.updated_at = timestamp


def _parse_record(record: dict, line_index: int) -> list[ParsedEntry]:
    if record.get("type") in ("user", "assistant"):
        return _parse_message_record(record, line_index)
    return [_other_entry(record, line_index)]


def _parse_message_record(record: dict, line_index: int) -> list[ParsedEntry]:
    message = record.get("message", {})
    role = message.get("role")
    content = message.get("content")
    base_uuid = record.get("uuid") or f"line{line_index}"
    parent_uuid = record.get("parentUuid")
    timestamp = record.get("timestamp")
    metadata = {"isSidechain": record.get("isSidechain", False), "isMeta": record.get("isMeta", False)}

    if isinstance(content, str):
        kind = "prompt" if role == "user" else "response"
        return [
            ParsedEntry(
                source_seq=line_index,
                external_uuid=base_uuid,
                parent_uuid=parent_uuid,
                seq=0,
                role=role,
                kind=kind,
                timestamp=timestamp,
                text=content,
                metadata=metadata,
                raw_json=json.dumps(record),
            )
        ]

    entries = []
    for seq, block in enumerate(content or []):
        entries.append(
            ParsedEntry(
                source_seq=line_index,
                external_uuid=base_uuid,
                parent_uuid=parent_uuid,
                seq=seq,
                role=role,
                kind=_block_kind(block, role),
                timestamp=timestamp,
                text=_block_text(block),
                metadata=metadata,
                raw_json=json.dumps(block),
            )
        )
    return entries


_BLOCK_KIND_MAP = {"tool_use": "tool_use", "tool_result": "tool_result", "thinking": "thinking"}


def _block_kind(block: dict, role: str | None) -> str:
    btype = block.get("type")
    if btype == "text":
        return "prompt" if role == "user" else "response"
    return _BLOCK_KIND_MAP.get(btype, "other")


def _block_text(block: dict) -> str | None:
    btype = block.get("type")
    if btype == "text":
        return block.get("text")
    if btype == "thinking":
        return block.get("thinking")
    if btype == "tool_use":
        return f"{block.get('name')}({json.dumps(block.get('input', {}))})"
    if btype == "tool_result":
        content = block.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return None
    return None


def _other_entry(record: dict, line_index: int) -> ParsedEntry:
    rtype = record.get("type") or "unknown"
    uuid = record.get("uuid") or record.get("messageId") or f"line{line_index}"
    return ParsedEntry(
        source_seq=line_index,
        external_uuid=uuid,
        parent_uuid=record.get("parentUuid"),
        seq=0,
        role=None,
        kind="other",
        timestamp=record.get("timestamp"),
        text=_other_text(record, rtype),
        metadata={"record_type": rtype},
        raw_json=json.dumps(record),
    )


def _other_text(record: dict, rtype: str) -> str | None:
    if rtype == "ai-title":
        return record.get("aiTitle")
    if rtype == "last-prompt":
        return record.get("lastPrompt")
    if rtype == "attachment":
        return json.dumps(record.get("attachment"))
    return None


@dataclass
class SessionScanResult:
    session_uuid: str
    project_slug: str
    is_new_session: bool
    new_entry_count: int
    session_id: int | None = None


@dataclass
class ScanSummary:
    results: list[SessionScanResult] = field(default_factory=list)

    @property
    def new_session_count(self) -> int:
        return sum(1 for r in self.results if r.is_new_session and r.new_entry_count)

    @property
    def total_new_entries(self) -> int:
        return sum(r.new_entry_count for r in self.results)

    @property
    def by_project(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.results:
            if r.new_entry_count:
                counts[r.project_slug] = counts.get(r.project_slug, 0) + r.new_entry_count
        return counts


def apply_session(
    conn: sqlite3.Connection,
    source_id: int | None,
    discovered: DiscoveredSession,
    *,
    dry_run: bool,
) -> SessionScanResult:
    """Ingest only the not-yet-seen lines of one session's jsonl file.

    Claude Code session files are append-only, so "already ingested" is
    simply "the first N lines", tracked via the session's marker.
    """
    lines = read_lines(discovered.path)
    session_row = (
        bookmark.get_session_row(conn, source_id, discovered.session_uuid)
        if source_id is not None
        else None
    )
    is_new_session = session_row is None
    session_id = None
    marker_count = 0
    if session_row is not None:
        session_id = session_row["id"]
        marker_count = bookmark.get_marker(conn, session_id).get("line", 0)

    new_lines = bookmark.new_items(lines, marker_count)
    if not new_lines:
        return SessionScanResult(
            discovered.session_uuid, discovered.project_slug, is_new_session, 0, session_id
        )

    parsed_session, new_entries = parse_lines(new_lines, start_index=marker_count)

    if dry_run:
        return SessionScanResult(
            discovered.session_uuid, discovered.project_slug, is_new_session, len(new_entries), session_id
        )

    if session_id is None:
        cursor = conn.execute(
            """
            INSERT INTO sessions
                (source_id, external_id, title, project_hint, created_at, updated_at, raw_locator)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_id,
                discovered.session_uuid,
                parsed_session.title,
                parsed_session.project_hint,
                parsed_session.created_at,
                parsed_session.updated_at,
                str(discovered.path),
            ),
        )
        session_id = cursor.lastrowid
    else:
        conn.execute(
            "UPDATE sessions SET title = COALESCE(?, title), updated_at = COALESCE(?, updated_at) WHERE id = ?",
            (parsed_session.title, parsed_session.updated_at, session_id),
        )

    for entry in new_entries:
        conn.execute(
            """
            INSERT INTO entries
                (session_id, source_seq, external_uuid, parent_uuid, seq, role, kind, timestamp, text, metadata, raw_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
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
            ),
        )

    all_texts = [
        row[0]
        for row in conn.execute("SELECT text FROM entries WHERE session_id = ? ORDER BY id", (session_id,))
    ]
    digest = bookmark.compute_digest(all_texts)
    bookmark.update_marker(conn, session_id, {"line": len(lines)}, digest)
    conn.commit()

    return SessionScanResult(
        discovered.session_uuid, discovered.project_slug, is_new_session, len(new_entries), session_id
    )


def scan_all(conn: sqlite3.Connection, root: Path | None = None, *, dry_run: bool = False) -> ScanSummary:
    source_id = (
        db.get_source_id(conn, SOURCE_NAME) if dry_run else db.get_or_create_source(conn, SOURCE_NAME)
    )
    results = [
        apply_session(conn, source_id, discovered, dry_run=dry_run)
        for discovered in discover_sessions(root)
    ]
    return ScanSummary(results=results)


def run_scan(db_path: Path, *, dry_run: bool = False, root: Path | None = None) -> ScanSummary:
    """`caca scan`'s command body: scan, report, and (unless dry-run) refresh embeddings."""
    conn = db.connect(db_path)
    summary = scan_all(conn, root, dry_run=dry_run)
    _print_scan_summary(summary, dry_run=dry_run)
    if not dry_run:
        _refresh_embeddings_for_touched_sessions(conn, summary)
    return summary


def _print_scan_summary(summary: ScanSummary, *, dry_run: bool) -> None:
    verb = "Would ingest" if dry_run else "Ingested"
    print(f"{verb} {summary.total_new_entries} new entries across {summary.new_session_count} new session(s).")
    for project, count in sorted(summary.by_project.items()):
        print(f"  {project}: {count} new entries")


def _refresh_embeddings_for_touched_sessions(conn: sqlite3.Connection, summary: ScanSummary) -> None:
    provider = embeddings.get_default_provider()
    if provider is None:
        if summary.total_new_entries:
            print("Note: embedding refresh skipped (no embedding provider configured yet; see caca-rhz).")
        return
    touched_session_ids = {
        result.session_id for result in summary.results if result.new_entry_count and result.session_id is not None
    }
    for session_id in touched_session_ids:
        rollup.refresh_session_embedding(conn, session_id, provider)
