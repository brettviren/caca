import json
import zipfile
from pathlib import Path

from caca import db
from caca.ingest.claude_ai import import_all


def _message(uuid: str, sender: str, text: str) -> dict:
    return {
        "uuid": uuid,
        "text": text,
        "content": [{"type": "text", "text": text}],
        "sender": sender,
        "created_at": "2026-07-04T00:00:00Z",
        "updated_at": "2026-07-04T00:00:00Z",
        "attachments": [],
        "files": [],
        "parent_message_uuid": "00000000-0000-4000-8000-000000000000",
    }


def _conversation(uuid: str, messages: list[dict]) -> dict:
    return {
        "uuid": uuid,
        "name": f"Conversation {uuid}",
        "summary": "",
        "created_at": "2026-07-04T00:00:00Z",
        "updated_at": "2026-07-04T00:00:00Z",
        "account": {"uuid": "acct-1"},
        "chat_messages": messages,
    }


def _write_export(path: Path, conversations: list[dict]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("conversations.json", json.dumps(conversations))


def test_import_dry_run_reports_but_does_not_write(tmp_path: Path):
    zip_path = tmp_path / "export.zip"
    _write_export(zip_path, [_conversation("c1", [_message("m1", "human", "hello")])])
    conn = db.connect(tmp_path / "caca.db")

    summary = import_all(conn, [zip_path], dry_run=True)

    assert summary.new_session_count == 1
    assert summary.total_new_entries == 1
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0


def test_import_real_run_is_idempotent(tmp_path: Path):
    zip_path = tmp_path / "export.zip"
    _write_export(zip_path, [_conversation("c1", [_message("m1", "human", "hello")])])
    conn = db.connect(tmp_path / "caca.db")

    summary1 = import_all(conn, [zip_path], dry_run=False)
    assert summary1.total_new_entries == 1
    assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 1

    summary2 = import_all(conn, [zip_path], dry_run=False)
    assert summary2.total_new_entries == 0
    assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 1


def test_reimport_of_extended_conversation_appends_only_new_messages(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    zip1 = tmp_path / "export1.zip"
    _write_export(zip1, [_conversation("c1", [_message("m1", "human", "hello")])])
    import_all(conn, [zip1], dry_run=False)

    zip2 = tmp_path / "export2.zip"
    _write_export(
        zip2,
        [_conversation("c1", [_message("m1", "human", "hello"), _message("m2", "assistant", "hi back")])],
    )
    summary = import_all(conn, [zip2], dry_run=False)

    assert summary.total_new_entries == 1
    assert summary.new_session_count == 0
    rows = conn.execute("SELECT text FROM entries ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["hello", "hi back"]
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1


def test_import_records_session_for_conversation_with_zero_messages(tmp_path: Path):
    zip_path = tmp_path / "export.zip"
    _write_export(zip_path, [_conversation("empty-1", [])])
    conn = db.connect(tmp_path / "caca.db")

    summary = import_all(conn, [zip_path], dry_run=False)

    assert summary.total_new_entries == 0
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1

    # a later export that adds messages to it is treated as an update, not a new session
    zip2 = tmp_path / "export2.zip"
    _write_export(zip2, [_conversation("empty-1", [_message("m1", "human", "now has content")])])
    summary2 = import_all(conn, [zip2], dry_run=False)
    assert summary2.new_session_count == 0
    assert summary2.total_new_entries == 1
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1


def test_import_multiple_zip_files(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    zip1 = tmp_path / "export1.zip"
    _write_export(zip1, [_conversation("c1", [_message("m1", "human", "hello")])])
    zip2 = tmp_path / "export2.zip"
    _write_export(zip2, [_conversation("c2", [_message("m2", "human", "other convo")])])

    summary = import_all(conn, [zip1, zip2], dry_run=False)
    assert summary.new_session_count == 2
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 2
