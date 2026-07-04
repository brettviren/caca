"""Ingestion of claude.ai data-export zip files (`caca import`).

Confirmed against a real export: conversations.json is a flat JSON list of
conversation objects {uuid, name, summary, created_at, updated_at,
account{uuid}, chat_messages[]}. Each chat_messages item is {uuid, text,
content[], sender(human|assistant), created_at, updated_at, attachments[],
files[], parent_message_uuid}. content blocks observed: type=text, thinking,
tool_use, tool_result, token_budget. attachments carry extracted_content text
for uploaded files; files only carry a file_uuid/file_name with no inline
content, so they are not indexed. users.json, memories.json, and
projects/*.json (project knowledge-base docs, not session history) are out
of scope here -- only conversations.json is ingested.
"""

from __future__ import annotations

import json
import sqlite3
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .. import bookmark, db, embeddings
from ..embeddings import rollup
from .model import ParsedEntry, ParsedSession

SOURCE_NAME = "claude-ai-web"

_BLOCK_KIND_MAP = {"tool_use": "tool_use", "tool_result": "tool_result", "thinking": "thinking"}


def read_conversations(zip_path: Path) -> list[dict]:
    with zipfile.ZipFile(zip_path) as zf, zf.open("conversations.json") as f:
        return json.load(f)


def parse_conversation(
    conversation: dict, start_index: int = 0
) -> tuple[ParsedSession, list[ParsedEntry]]:
    """Parse one claude.ai conversation into session metadata + normalized entries.

    `start_index` is how many chat_messages were already ingested for this
    conversation (nonzero when a later export appends new trailing messages).
    """
    session = ParsedSession(
        title=conversation.get("name"),
        created_at=conversation.get("created_at"),
        updated_at=conversation.get("updated_at"),
    )
    entries: list[ParsedEntry] = []
    messages = conversation.get("chat_messages") or []
    for offset, message in enumerate(messages[start_index:]):
        entries.extend(_parse_message(message, start_index + offset))
    return session, entries


def _parse_message(message: dict, message_index: int) -> list[ParsedEntry]:
    sender = message.get("sender")
    role = "user" if sender == "human" else "assistant"
    external_uuid = message.get("uuid") or f"msg{message_index}"
    parent_uuid = message.get("parent_message_uuid")
    timestamp = message.get("created_at")
    metadata = {"sender": sender}

    entries = []
    seq = 0
    for block in message.get("content") or []:
        entries.append(
            ParsedEntry(
                source_seq=message_index,
                external_uuid=external_uuid,
                parent_uuid=parent_uuid,
                seq=seq,
                role=role,
                kind=_block_kind(block.get("type"), role),
                timestamp=timestamp,
                text=_block_text(block),
                metadata=metadata,
                raw_json=json.dumps(block),
            )
        )
        seq += 1

    for attachment in message.get("attachments") or []:
        text = attachment.get("extracted_content")
        if not text:
            continue
        entries.append(
            ParsedEntry(
                source_seq=message_index,
                external_uuid=external_uuid,
                parent_uuid=parent_uuid,
                seq=seq,
                role=role,
                kind="attachment",
                timestamp=timestamp,
                text=text,
                metadata={
                    **metadata,
                    "file_name": attachment.get("file_name"),
                    "file_type": attachment.get("file_type"),
                },
                raw_json=json.dumps(attachment),
            )
        )
        seq += 1

    return entries


def _block_kind(block_type: str | None, role: str) -> str:
    if block_type == "text":
        return "prompt" if role == "user" else "response"
    return _BLOCK_KIND_MAP.get(block_type, "other")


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


@dataclass
class ConversationImportResult:
    conversation_uuid: str
    is_new_session: bool
    new_entry_count: int
    session_id: int | None = None


@dataclass
class ImportSummary:
    results: list[ConversationImportResult] = field(default_factory=list)

    @property
    def new_session_count(self) -> int:
        return sum(1 for r in self.results if r.is_new_session and r.new_entry_count)

    @property
    def total_new_entries(self) -> int:
        return sum(r.new_entry_count for r in self.results)


def apply_conversation(
    conn: sqlite3.Connection,
    source_id: int | None,
    conversation: dict,
    *,
    dry_run: bool,
) -> ConversationImportResult:
    """Ingest only the not-yet-seen trailing chat_messages of one conversation.

    A later export of the same conversation may include messages appended
    since a previous import, so "already ingested" is "the first N messages",
    tracked via the session's marker (message_count).
    """
    external_id = conversation.get("uuid")
    messages = conversation.get("chat_messages") or []
    session_row = (
        bookmark.get_session_row(conn, source_id, external_id) if source_id is not None else None
    )
    is_new_session = session_row is None
    session_id = None
    marker_count = 0
    if session_row is not None:
        session_id = session_row["id"]
        marker_count = bookmark.get_marker(conn, session_id).get("message_count", 0)

    new_messages = bookmark.new_items(messages, marker_count)
    if not new_messages and not is_new_session:
        return ConversationImportResult(external_id, is_new_session, 0, session_id)

    parsed_session, new_entries = parse_conversation(conversation, start_index=marker_count)

    if dry_run:
        return ConversationImportResult(external_id, is_new_session, len(new_entries), session_id)

    if session_id is None:
        # Recorded even for a conversation with zero chat_messages, so an
        # empty-but-real conversation is still discoverable and so a later
        # export that adds messages to it is treated as an update, not new.
        cursor = conn.execute(
            "INSERT INTO sessions (source_id, external_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (
                source_id,
                external_id,
                parsed_session.title,
                parsed_session.created_at,
                parsed_session.updated_at,
            ),
        )
        session_id = cursor.lastrowid
    else:
        conn.execute(
            "UPDATE sessions SET title = COALESCE(?, title), updated_at = COALESCE(?, updated_at) WHERE id = ?",
            (parsed_session.title, parsed_session.updated_at, session_id),
        )

    if new_entries:
        db.insert_entries(conn, session_id, new_entries)

    digest = bookmark.compute_digest(db.session_texts_ordered(conn, session_id))
    bookmark.update_marker(conn, session_id, {"message_count": len(messages)}, digest)
    conn.commit()

    return ConversationImportResult(external_id, is_new_session, len(new_entries), session_id)


def import_zip(
    conn: sqlite3.Connection, source_id: int | None, zip_path: Path, *, dry_run: bool
) -> list[ConversationImportResult]:
    conversations = read_conversations(zip_path)
    return [apply_conversation(conn, source_id, c, dry_run=dry_run) for c in conversations]


def import_all(
    conn: sqlite3.Connection, zip_paths: list[Path], *, dry_run: bool = False
) -> ImportSummary:
    source_id = (
        db.get_source_id(conn, SOURCE_NAME) if dry_run else db.get_or_create_source(conn, SOURCE_NAME)
    )
    results: list[ConversationImportResult] = []
    for zip_path in zip_paths:
        results.extend(import_zip(conn, source_id, zip_path, dry_run=dry_run))
    return ImportSummary(results=results)


def run_import(db_path: Path, zip_paths: tuple[Path, ...] | list[Path], *, dry_run: bool = False) -> ImportSummary:
    """`caca import`'s command body: import, report, and (unless dry-run) refresh embeddings."""
    conn = db.connect(db_path)
    summary = import_all(conn, list(zip_paths), dry_run=dry_run)
    _print_import_summary(summary, dry_run=dry_run)
    if not dry_run:
        _refresh_embeddings_for_touched_sessions(conn, summary)
    return summary


def _print_import_summary(summary: ImportSummary, *, dry_run: bool) -> None:
    verb = "Would import" if dry_run else "Imported"
    print(f"{verb} {summary.total_new_entries} new entries across {summary.new_session_count} new conversation(s).")


def _refresh_embeddings_for_touched_sessions(conn: sqlite3.Connection, summary: ImportSummary) -> None:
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
