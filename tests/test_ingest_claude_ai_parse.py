import json
import zipfile
from pathlib import Path

from caca.ingest import claude_ai as ca

REAL_EXPORT_DIR = Path(
    "/home/bv/Documents/claude-history/"
    "data-2fc40f7f-4b54-4b2b-ba78-88d73997377f-1782474793-025b87d3-batch-0000"
)


def _conversation(chat_messages: list[dict]) -> dict:
    return {
        "uuid": "conv-1",
        "name": "Test conversation",
        "summary": "a summary",
        "created_at": "2026-07-04T00:00:00Z",
        "updated_at": "2026-07-04T00:01:00Z",
        "account": {"uuid": "acct-1"},
        "chat_messages": chat_messages,
    }


def _message(uuid: str, sender: str, content: list[dict], **extra) -> dict:
    return {
        "uuid": uuid,
        "text": "",
        "content": content,
        "sender": sender,
        "created_at": "2026-07-04T00:00:00Z",
        "updated_at": "2026-07-04T00:00:00Z",
        "attachments": [],
        "files": [],
        "parent_message_uuid": "00000000-0000-4000-8000-000000000000",
        **extra,
    }


def test_parse_conversation_maps_sender_and_block_kinds():
    conversation = _conversation(
        [
            _message("m1", "human", [{"type": "text", "text": "hi there"}]),
            _message(
                "m2",
                "assistant",
                [
                    {"type": "thinking", "thinking": "let me think"},
                    {"type": "text", "text": "here is my reply"},
                    {"type": "tool_use", "name": "conversation_search", "input": {"query": "x"}},
                    {"type": "tool_result", "tool_use_id": "t1", "content": "found stuff"},
                    {"type": "token_budget", "remaining": None},
                ],
            ),
        ]
    )
    session, entries = ca.parse_conversation(conversation)

    assert session.title == "Test conversation"
    kinds = [e.kind for e in entries]
    assert kinds == ["prompt", "thinking", "response", "tool_use", "tool_result", "other"]
    assert entries[0].role == "user"
    assert entries[1].role == "assistant"
    assert entries[3].text is not None and "conversation_search" in entries[3].text
    assert entries[4].text == "found stuff"


def test_parse_conversation_indexes_attachment_extracted_content():
    conversation = _conversation(
        [
            _message(
                "m1",
                "human",
                [{"type": "text", "text": "see attached"}],
                attachments=[{"file_name": "log.txt", "file_type": "txt", "extracted_content": "log contents"}],
            )
        ]
    )
    _, entries = ca.parse_conversation(conversation)
    assert [e.kind for e in entries] == ["prompt", "attachment"]
    assert entries[1].text == "log contents"


def test_parse_conversation_skips_files_without_content():
    conversation = _conversation(
        [_message("m1", "human", [{"type": "text", "text": "hi"}], files=[{"file_uuid": "f1", "file_name": ""}])]
    )
    _, entries = ca.parse_conversation(conversation)
    assert len(entries) == 1  # the files[] entry contributes nothing indexable


def test_parse_conversation_start_index_only_parses_new_messages():
    conversation = _conversation(
        [
            _message("m1", "human", [{"type": "text", "text": "first"}]),
            _message("m2", "assistant", [{"type": "text", "text": "second"}]),
        ]
    )
    _, entries = ca.parse_conversation(conversation, start_index=1)
    assert len(entries) == 1
    assert entries[0].text == "second"
    assert entries[0].source_seq == 1


def test_read_conversations_from_real_zip_roundtrip(tmp_path: Path):
    zip_path = tmp_path / "export.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("conversations.json", json.dumps([_conversation([_message("m1", "human", [])])]))
    conversations = ca.read_conversations(zip_path)
    assert len(conversations) == 1
    assert conversations[0]["uuid"] == "conv-1"


def test_parse_real_export_smoke():
    real_file = REAL_EXPORT_DIR / "conversations.json"
    if not real_file.exists():
        return
    conversations = json.loads(real_file.read_text())
    total_entries = 0
    for conversation in conversations:
        _, entries = ca.parse_conversation(conversation)
        total_entries += len(entries)
    assert len(conversations) > 0
    assert total_entries > 0
