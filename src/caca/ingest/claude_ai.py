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
import zipfile
from pathlib import Path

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
