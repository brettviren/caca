import json
from pathlib import Path

from caca import db
from caca.ingest.claude_code import scan_all


def _write_session(root: Path, project: str, uuid: str, records: list[dict]) -> Path:
    proj_dir = root / project
    proj_dir.mkdir(parents=True, exist_ok=True)
    path = proj_dir / f"{uuid}.jsonl"
    with path.open("a") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    return path


def _msg(uuid: str, role: str, text: str) -> dict:
    return {"type": role, "uuid": uuid, "timestamp": "2026-07-04T00:00:00Z", "message": {"role": role, "content": text}}


def test_scan_dry_run_reports_but_does_not_write(tmp_path: Path):
    projects_root = tmp_path / "projects"
    _write_session(projects_root, "-srv-bv-dev-caca", "s1", [_msg("u1", "user", "hello")])
    conn = db.connect(tmp_path / "caca.db")

    summary = scan_all(conn, projects_root, dry_run=True)

    assert summary.new_session_count == 1
    assert summary.total_new_entries == 1
    assert summary.by_project == {"-srv-bv-dev-caca": 1}
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 0


def test_scan_real_run_writes_and_is_idempotent(tmp_path: Path):
    projects_root = tmp_path / "projects"
    _write_session(projects_root, "-srv-bv-dev-caca", "s1", [_msg("u1", "user", "hello")])
    conn = db.connect(tmp_path / "caca.db")

    summary1 = scan_all(conn, projects_root, dry_run=False)
    assert summary1.new_session_count == 1
    assert summary1.total_new_entries == 1
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 1

    summary2 = scan_all(conn, projects_root, dry_run=False)
    assert summary2.total_new_entries == 0
    assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 1


def test_scan_ingests_only_appended_lines(tmp_path: Path):
    projects_root = tmp_path / "projects"
    path = _write_session(projects_root, "-srv-bv-dev-caca", "s1", [_msg("u1", "user", "hello")])
    conn = db.connect(tmp_path / "caca.db")
    scan_all(conn, projects_root, dry_run=False)

    with path.open("a") as f:
        f.write(json.dumps(_msg("a1", "assistant", "hi back")) + "\n")

    summary = scan_all(conn, projects_root, dry_run=False)
    assert summary.total_new_entries == 1
    assert summary.new_session_count == 0  # not a new session, just appended to
    rows = conn.execute("SELECT text FROM entries ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["hello", "hi back"]


def test_scan_dry_run_then_real_run_produces_same_content(tmp_path: Path):
    projects_root = tmp_path / "projects"
    _write_session(
        projects_root,
        "-srv-bv-dev-caca",
        "s1",
        [_msg("u1", "user", "hello"), _msg("a1", "assistant", "hi")],
    )
    conn = db.connect(tmp_path / "caca.db")

    dry = scan_all(conn, projects_root, dry_run=True)
    real = scan_all(conn, projects_root, dry_run=False)

    assert dry.total_new_entries == real.total_new_entries
    assert dry.new_session_count == real.new_session_count
