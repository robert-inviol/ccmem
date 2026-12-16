"""Rewriter tests over synthetic ~/.claude trees in tmp_path. Fake secrets are built at runtime."""

import json
import os
from pathlib import Path

import pytest

from ccmem import redact, redact_files
from ccmem.redact_files import (
    TargetClass,
    apply_targets,
    discover_targets,
    running_session_ids,
    scan_file,
)

GH = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
PW = "Pw" + "9xQ2mZ7kL4vB"
RUNNING_ID = "11111111-2222-3333-4444-555555555555"
ENDED_ID = "66666666-7777-8888-9999-000000000000"


@pytest.fixture(autouse=True)
def local_key(tmp_path, monkeypatch):
    monkeypatch.setenv(redact.KEY_FILE_ENV, str(tmp_path / "keydir" / "hmac.key"))


def _line(record: dict) -> str:
    return json.dumps(record, separators=(",", ":"), ensure_ascii=False)


def transcript_lines(session_id: str) -> list[str]:
    return [
        _line({"type": "custom-title", "customTitle": "t", "sessionId": session_id}),
        _line({
            "type": "user", "uuid": "u-1", "sessionId": session_id,
            "timestamp": "2026-11-01T00:00:00Z",
            "message": {"role": "user", "content": f"use {GH} please, café"},
        }),
        _line({
            "type": "assistant", "uuid": "u-2", "sessionId": session_id,
            "timestamp": "2026-11-01T00:00:01Z",
            "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": f"the token is {GH}", "signature": "c2ln" * 30},
                {"type": "tool_use", "id": "t1", "name": "Bash",
                 "input": {"command": f"export DB_PASSWORD={PW}"}},
            ]},
        }),
        _line({"type": "user", "uuid": "u-3", "message": {"content": "nothing to see"}}),
        "this line is not json " + GH,
    ]


def make_home(tmp_path: Path) -> Path:
    home = tmp_path / "claude"
    project = home / "projects" / "-home-x"
    (project / "memory").mkdir(parents=True)
    for session_id in (RUNNING_ID, ENDED_ID):
        (project / f"{session_id}.jsonl").write_text("\n".join(transcript_lines(session_id)) + "\n")
    sub = project / ENDED_ID / "subagents"
    sub.mkdir(parents=True)
    (sub / "agent-a.jsonl").write_text("\n".join(transcript_lines(ENDED_ID)) + "\n")
    (project / "memory" / "note.md").write_text(f"# Note\n\npassword={PW}\n")
    (home / "paste-cache").mkdir()
    (home / "paste-cache" / "p.txt").write_text(f"pasted {GH}\n")
    (home / "paste-cache" / "image.bin").write_bytes(b"\xff\xfe" + GH.encode())
    for session_id in (RUNNING_ID, ENDED_ID):
        history = home / "file-history" / session_id
        history.mkdir(parents=True)
        (history / "abc@v1").write_text(f"DB_PASSWORD={PW}\n")
    sessions = home / "sessions"
    sessions.mkdir()
    stat = Path(f"/proc/{os.getpid()}/stat").read_text()
    proc_start = stat.rsplit(")", 1)[1].split()[19]
    (sessions / "1.json").write_text(json.dumps({"pid": os.getpid(), "sessionId": RUNNING_ID, "procStart": proc_start}))
    (sessions / "2.json").write_text(json.dumps({"pid": os.getpid(), "sessionId": ENDED_ID, "procStart": "1"}))
    return home


def test_running_sessions_need_matching_start(tmp_path) -> None:
    assert running_session_ids(make_home(tmp_path)) == {RUNNING_ID}


def test_discover_classes(tmp_path) -> None:
    home = make_home(tmp_path)
    classes = {t.relative: t.target_class for t in discover_targets(home, "all")}
    assert classes[f"projects/-home-x/{ENDED_ID}.jsonl"] is TargetClass.TRANSCRIPT
    assert classes[f"projects/-home-x/{ENDED_ID}/subagents/agent-a.jsonl"] is TargetClass.SUBAGENT
    assert classes["projects/-home-x/memory/note.md"] is TargetClass.MEMORY
    assert classes["paste-cache/p.txt"] is TargetClass.AUX


def test_scan_reports_without_values(tmp_path) -> None:
    home = make_home(tmp_path)
    target = next(t for t in discover_targets(home, "transcripts") if t.session_id == ENDED_ID and t.target_class is TargetClass.TRANSCRIPT)
    scan = scan_file(target)
    rules = sorted((f["rule_id"], f["line"], f["in_thinking"]) for f in scan.findings)
    assert ("github-token", 2, False) in rules
    assert ("github-token", 3, True) in rules
    assert ("password-assignment", 3, False) in rules
    assert scan.unparsed_lines == 1
    blob = json.dumps(scan.findings)
    assert GH not in blob and PW not in blob


def test_apply_rewrites_ended_sessions_only(tmp_path) -> None:
    home = make_home(tmp_path)
    backup = tmp_path / "backup"
    project = home / "projects" / "-home-x"
    running_before = (project / f"{RUNNING_ID}.jsonl").read_bytes()
    ended_path = project / f"{ENDED_ID}.jsonl"
    original = ended_path.read_bytes()
    os.chmod(ended_path, 0o600)

    results = {r.relative: r for r in apply_targets(discover_targets(home, "all"), home, backup)}

    assert results[f"projects/-home-x/{RUNNING_ID}.jsonl"].status == "skipped: running session"
    assert (project / f"{RUNNING_ID}.jsonl").read_bytes() == running_before
    assert results[f"projects/-home-x/{ENDED_ID}.jsonl"].status == "redacted"
    # The one residual is the non-JSON line, which apply leaves byte-identical.
    assert results[f"projects/-home-x/{ENDED_ID}.jsonl"].residual_findings == 1
    assert results["paste-cache/p.txt"].status == "redacted"
    assert GH not in (home / "paste-cache" / "p.txt").read_text()
    assert results["paste-cache/image.bin"].status == "skipped: not text"
    assert results[f"file-history/{RUNNING_ID}/abc@v1"].status == "skipped: running session"
    assert PW in (home / "file-history" / RUNNING_ID / "abc@v1").read_text()
    assert results[f"file-history/{ENDED_ID}/abc@v1"].status == "redacted"
    assert PW not in (home / "file-history" / ENDED_ID / "abc@v1").read_text()

    new = ended_path.read_bytes()
    old_lines, new_lines = original.splitlines(), new.splitlines()
    assert len(old_lines) == len(new_lines)
    assert old_lines[0] == new_lines[0]
    assert old_lines[3] == new_lines[3]
    assert old_lines[4] == new_lines[4]
    assert old_lines[1] != new_lines[1]
    for old_line, new_line in zip(old_lines[:4], new_lines[:4], strict=True):
        assert json.loads(old_line).get("uuid") == json.loads(new_line).get("uuid")
    user = json.loads(new_lines[1])
    assert GH not in user["message"]["content"]
    assert "café" in user["message"]["content"]
    assistant_old, assistant_new = json.loads(old_lines[2]), json.loads(new_lines[2])
    assert assistant_new["message"]["content"][0] == assistant_old["message"]["content"][0]
    assert PW not in json.dumps(assistant_new["message"]["content"][1])
    assert (os.stat(ended_path).st_mode & 0o777) == 0o600

    assert (backup / f"projects/-home-x/{ENDED_ID}.jsonl").read_bytes() == original
    assert (backup.stat().st_mode & 0o777) == 0o700
    sub = project / ENDED_ID / "subagents" / "agent-a.jsonl"
    assert GH not in json.loads(sub.read_text().splitlines()[1])["message"]["content"]

    note = (project / "memory" / "note.md").read_text()
    assert PW not in note
    assert "[REDACTED:password-assignment:" in note
    assert PW in (backup / "projects/-home-x/memory/note.md").read_text()


def test_apply_is_idempotent(tmp_path) -> None:
    home = make_home(tmp_path)
    apply_targets(discover_targets(home, "all"), home, tmp_path / "b1")
    second = apply_targets(discover_targets(home, "all"), home, tmp_path / "b2")
    assert {r.status for r in second} <= {"unchanged", "skipped: running session", "skipped: not text"}
    assert not (tmp_path / "b2" / "projects").exists()


def test_apply_refuses_file_changed_underneath(tmp_path, monkeypatch) -> None:
    home = make_home(tmp_path)
    path = home / "projects" / "-home-x" / f"{ENDED_ID}.jsonl"
    real_rewrite = redact_files.rewrite_jsonl

    def rewrite_then_append(data: bytes):
        result = real_rewrite(data)
        with path.open("ab") as handle:
            handle.write(b'{"type":"late"}\n')
        return result

    monkeypatch.setattr(redact_files, "rewrite_jsonl", rewrite_then_append)
    target = next(t for t in discover_targets(home, "transcripts") if t.path == path)
    (result,) = apply_targets([target], home, tmp_path / "backup")
    assert result.status.startswith("failed: file changed")
    assert path.read_text().endswith('{"type":"late"}\n')
    assert GH in path.read_text()
    assert not list(path.parent.glob(".*.redact"))


def test_verify_rejects_line_count_change() -> None:
    with pytest.raises(redact_files.ApplyError):
        redact_files.verify_jsonl(b'{"a":1}\n{"b":2}\n', b'{"a":1}\n')


def test_lone_surrogate_line_round_trips() -> None:
    raw = ('{"uuid":"u","text":"\\ud800 ' + GH + '"}\n').encode()
    new, count, changed = redact_files.rewrite_jsonl(raw)
    assert count == 1 and changed == 1
    assert GH not in new.decode()
    assert json.loads(new)["uuid"] == "u"

