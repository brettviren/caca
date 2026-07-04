import json
from pathlib import Path

import pytest

from caca.search.output import format_json, format_results, format_summary, truncate, write_output


def _result(**overrides) -> dict:
    base = {
        "entry_id": 1,
        "session_id": 1,
        "kind": "response",
        "role": "assistant",
        "timestamp": "2026-07-04T00:00:00Z",
        "text": "here is my answer",
        "raw_json": json.dumps({"type": "text", "text": "here is my answer"}),
        "rank": 0.5,
        "session_external_id": "sess-1",
        "session_title": "My Session",
        "project_hint": "/srv/x",
        "source": "claude-code",
    }
    base.update(overrides)
    return base


def test_format_json_nests_raw_source_record():
    results = [_result()]
    parsed = json.loads(format_json(results))
    assert len(parsed) == 1
    record = parsed[0]
    assert record["source"] == "claude-code"
    assert record["session_title"] == "My Session"
    assert record["entry"]["kind"] == "response"
    assert record["entry"]["raw"] == {"type": "text", "text": "here is my answer"}


def test_format_json_handles_missing_raw_json():
    results = [_result(raw_json=None)]
    parsed = json.loads(format_json(results))
    assert parsed[0]["entry"]["raw"] is None


def test_format_summary_includes_header_and_text():
    results = [_result()]
    text = format_summary(results)
    assert "[1]" in text
    assert "claude-code" in text
    assert "My Session" in text
    assert "here is my answer" in text


def test_format_summary_multiple_results_are_separated():
    results = [_result(text="first"), _result(text="second")]
    text = format_summary(results)
    assert "[1]" in text and "[2]" in text
    assert text.index("first") < text.index("second")


def test_format_results_dispatches_by_format_name():
    results = [_result()]
    assert format_results(results, "json") == format_json(results)
    assert format_results(results, "summary") == format_summary(results)
    with pytest.raises(ValueError):
        format_results(results, "xml")


def test_truncate_keeps_top_n():
    results = [_result(entry_id=i) for i in range(5)]
    assert [r["entry_id"] for r in truncate(results, 2)] == [0, 1]
    assert len(truncate(results, 100)) == 5
    assert truncate(results, 0) == []


def test_write_output_dash_and_none_go_to_stdout(capsys):
    write_output("hello", "-")
    write_output("world", None)
    out = capsys.readouterr().out
    assert out == "hello\nworld\n"


def test_write_output_path_writes_to_file(tmp_path: Path):
    out_path = tmp_path / "results.txt"
    write_output("hello", str(out_path))
    assert out_path.read_text() == "hello\n"
