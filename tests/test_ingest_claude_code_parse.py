import json

from caca.ingest import claude_code as cc


def _line(record: dict) -> str:
    return json.dumps(record)


def test_parse_user_text_message():
    lines = [
        _line(
            {
                "type": "user",
                "uuid": "u1",
                "parentUuid": None,
                "timestamp": "2026-07-04T00:00:00Z",
                "cwd": "/srv/bv/dev/caca",
                "message": {"role": "user", "content": "hello there"},
            }
        )
    ]
    session, entries = cc.parse_lines(lines)
    assert len(entries) == 1
    e = entries[0]
    assert e.kind == "prompt"
    assert e.role == "user"
    assert e.text == "hello there"
    assert e.external_uuid == "u1"
    assert session.project_hint == "/srv/bv/dev/caca"


def test_parse_assistant_content_blocks():
    lines = [
        _line(
            {
                "type": "assistant",
                "uuid": "a1",
                "timestamp": "2026-07-04T00:00:01Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "pondering"},
                        {"type": "text", "text": "here is my answer"},
                        {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}},
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": "file1\nfile2",
                        },
                    ],
                },
            }
        )
    ]
    _, entries = cc.parse_lines(lines)
    assert [e.kind for e in entries] == ["thinking", "response", "tool_use", "tool_result"]
    assert entries[0].text == "pondering"
    assert entries[1].text == "here is my answer"
    assert "Bash" in entries[2].text
    assert entries[3].text == "file1\nfile2"
    # all four blocks share the message uuid but differ by seq
    assert {e.external_uuid for e in entries} == {"a1"}
    assert [e.seq for e in entries] == [0, 1, 2, 3]


def test_parse_ai_title_and_last_prompt_as_other():
    lines = [
        _line({"type": "ai-title", "aiTitle": "My session title"}),
        _line({"type": "last-prompt", "lastPrompt": "do the thing", "leafUuid": "leaf1"}),
        _line({"type": "mode", "mode": "normal"}),
    ]
    session, entries = cc.parse_lines(lines)
    assert session.title == "My session title"
    assert [e.kind for e in entries] == ["other", "other", "other"]
    assert entries[0].text == "My session title"
    assert entries[1].text == "do the thing"
    assert entries[2].text is None


def test_parse_lines_skips_blank_and_malformed_lines():
    lines = ["", "   ", "{not valid json", _line({"type": "mode", "mode": "normal"})]
    _, entries = cc.parse_lines(lines)
    assert len(entries) == 1


def test_start_index_offsets_synthesized_uuids():
    lines = [_line({"type": "mode", "mode": "normal"})]
    _, entries = cc.parse_lines(lines, start_index=5)
    assert entries[0].external_uuid == "line5"


def test_parse_real_session_file_smoke():
    from pathlib import Path

    real_file = Path(
        "/home/bv/.claude/projects/-srv-bv-dev-lathe/98cd1064-6f8f-4894-9da0-a88991f3132f.jsonl"
    )
    if not real_file.exists():
        return
    lines = cc.read_lines(real_file)
    session, entries = cc.parse_lines(lines)
    assert len(entries) > 0
    assert any(e.kind == "thinking" for e in entries)
    assert any(e.kind == "tool_use" for e in entries)
    assert session.project_hint == "/srv/bv/dev/lathe"
