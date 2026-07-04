import json

import pytest

from caca.search.output import format_json, format_results, format_summary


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
