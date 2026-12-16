"""`mem` CLI tests: the lookups, sessions, status and timeline in plain text and --json form
over a fixture world."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from memfixtures import AGENT, GH, S1, S2, World, make_world

from ccmem import redact
from ccmem.cli import Locations, MemError
from ccmem.session_index import build
from ccmem.ui.commands import run
from ccmem.ui.theme import Ui

PLAIN = Ui(plain=True, width=120)


@pytest.fixture(autouse=True)
def hmac_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(redact.KEY_FILE_ENV, str(tmp_path / "keydir" / "hmac.key"))


@pytest.fixture
def world(tmp_path: Path) -> World:
    world = make_world(tmp_path)
    build(projects_root=world.projects, out_path=world.sessions_index,
          shadow_log=world.shadow_log, notes_index=world.notes_index, workers=1)
    return world


def locations(world: World) -> Locations:
    root = world.projects.parent
    return Locations(notes_index=world.notes_index, experiment_index=world.experiment_index,
                     sessions_index=world.sessions_index, shadow_log=world.shadow_log,
                     projects_root=world.projects, state_dir=root / "state",
                     claude_home=root / "claude", episodes_dir=root / "episodes",
                     cards_dir=root / "cards", card_cache=root / "card-cache",
                     data_dir=root / "data", share_dir=root / "share",
                     vectors=root / "data" / "meaning-vectors.sqlite")


def mem(world: World, *argv: str) -> str:
    return run(list(argv), locations(world), PLAIN)


def mem_json(world: World, *argv: str):
    command, *rest = argv
    return json.loads(mem(world, command, "--json", *rest))


def test_search_lists_notes_with_snippets_and_sessions(world):
    out = mem(world, "search", "gateway", "deploy", "order", "INV-4001")
    assert out.splitlines()[1].startswith('4 notes for "gateway deploy order INV-4001"')
    assert " 1  project_a.md  -home-x" in out
    assert "[gateway]" in out
    assert "names: ticket:INV-4001" in out
    assert "wrote, mentioned" in out
    assert "rank score" not in out
    assert "rank score" in mem(world, "search", "gateway", "--details")


def test_search_json(world):
    result = mem_json(world, "search", "INV-4001", "-k", "3")
    top = result["hits"][0]
    assert top["note_id"] == "-home-x/memory/project_a.md"
    assert top["entity_hits"] == ["ticket:INV-4001"]
    assert top["sessions"][0]["session_id"] == S1
    assert top["sessions"][0]["relations"] == ["wrote", "mentioned"]
    assert top["sessions"][0]["last"].endswith("+13:00")


def test_search_folder_filter_and_retrievers(world):
    result = mem_json(world, "search", "local", "times", "--folder", "home-y")
    assert [h["note_id"] for h in result["hits"]] == ["-home-y/memory/feedback_z.md"]
    bm25 = mem_json(world, "search", "horizon", "--retriever", "bm25")
    assert bm25["hits"][0]["note_id"] == "-home-x/memory/project_b.md"
    entity = mem_json(world, "search", "INV-4003", "--retriever", "entity")
    assert entity["hits"][0]["note_id"] == "-home-x/memory/project_c.md"


def test_search_hybrid_names_missing_index(world):
    with pytest.raises(MemError, match="experiment index"):
        mem(world, "search", "gateway", "--retriever", "hybrid")


def test_note_shows_text_links_sessions_and_use(world):
    out = mem(world, "note", "project_b")
    assert out.splitlines()[0] == "project_b.md  state"
    assert "INV-4002 camera calibration" in out
    assert "linked from  project_a.md" in out
    assert "ticket       INV-4002, INV-4009" in out
    assert "pasted       never" in out
    assert "helped       not recorded" in out
    assert "Focal length from the horizon." in out
    assert "edited" in out and "Review B" in out


def test_note_json_has_sessions_and_use(world):
    note = mem_json(world, "note", "project-a")
    assert note["note_id"] == "-home-x/memory/project_a.md"
    assert note["links"] == ["project_b"]
    assert note["entities"]["ticket"] == ["INV-4001", "INV-4009"]
    assert note["kind"] == "project"
    assert {s["session_id"] for s in note["sessions"]} == {S1}
    assert note["use"] == {"pasted": 0, "sessions": 0, "last": None, "outcomes": None,
                           "disputed": []}
    sessions = mem_json(world, "note", "--", "-home-x/memory/project_b.md")["sessions"]
    by_id = {s["session_id"]: s for s in sessions}
    assert set(by_id) == {S1, S2, AGENT}
    assert by_id[S1]["relations"] == ["edited"]
    assert by_id[AGENT]["is_subagent"] is True
    assert by_id[S2]["first"] == "2026-11-01T14:00:00+13:00"


def test_note_resolution_errors(world):
    with pytest.raises(MemError, match="matches 4 notes"):
        mem(world, "note", "project")
    with pytest.raises(MemError, match="no note matches"):
        mem(world, "note", "nothing_like_it")


def test_entity_lists_notes_and_sessions(world):
    out = mem(world, "entity", "INV-4002")
    assert out.splitlines()[1] == "ticket INV-4002"
    assert "project_b.md  INV-4002 camera calibration" in out
    assert "Sessions: 2" in out


def test_entity_json(world):
    result = mem_json(world, "entity", "acme-hive#811")
    assert (result["kind"], result["value"]) == ("pr", "acme-hive#811")
    assert [n["note_id"] for n in result["notes"]] == ["-home-x/memory/project_a.md"]
    assert [s["session_id"] for s in result["sessions"]] == [S1]
    assert result["sessions"][0]["sources"] == ["pr_link"]
    with pytest.raises(MemError, match="not a ticket id"):
        mem(world, "entity", "hello")


def test_session_shows_its_summary_and_the_notes_it_touched(world, tmp_path):
    (tmp_path / "episodes").mkdir()
    (tmp_path / "episodes" / f"{S1}.json").write_text(json.dumps({"session_id": S1, "episodes": [{
        "session_id": S1, "segment": 0, "part": 0, "started": "2026-11-20T01:00:00Z",
        "ended": "2026-11-20T02:00:00Z", "title": "Gateway deploy order", "goal": "Fix INV-4001.",
        "outcome": "Merged acme-hive#811.",
        "items": [{"kind": "correction", "text": "Deploy the gateway first.", "refs": [],
                   "record_uuids": []}]}]}))
    out = mem(world, "session", S1[:8])
    assert "2 prompts, 7 tool calls" in out
    assert "Its summary" in out and "Gateway deploy order" in out
    assert "goal     Fix INV-4001." in out and "outcome  Merged acme-hive#811." in out
    assert "items    1 correction" in out
    assert "project_b.md  edited" in out
    assert GH not in out
    full = mem(world, "session", S1[:8], "--full")
    assert "  correction  Deploy the gateway first." in full
    assert mem_json(world, "session", S1)["summary"][0]["title"] == "Gateway deploy order"


def test_index_sessions(world):
    out = mem(world, "index", "--sessions")
    assert out.startswith("sessions: ")
    assert "skipped: 3" in out
    runs = mem_json(world, "index", "--sessions")
    assert runs[0]["target"] == "sessions"
    assert runs[0]["counts"]["links"]["recalled"] == 2


def test_index_notes(world):
    runs = mem_json(world, "index", "--notes")
    assert runs[0]["target"] == "notes"
    assert runs[0]["counts"]["memory_notes"] > 0


# ------------------------------------------------------------------- status and sessions


LIVE = "eeeeeeee-1111-2222-3333-444444444444"
UNHOOKED = "ffffffff-1111-2222-3333-444444444444"


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def sidecar_world(world: World) -> None:
    """A live session with the hook, one without, a paste, a failed summary and a scrub."""
    import os
    from datetime import datetime

    from ccmem.activity import LOCAL_ZONE

    now = datetime.now(LOCAL_ZONE).isoformat(timespec="seconds")
    root = world.projects.parent
    claude = root / "claude"
    (claude / "sessions").mkdir(parents=True)
    (claude / "settings.json").write_text(json.dumps({"hooks": {
        event: [{"hooks": [{"type": "command", "command": "python -m ccmem.hook"}]}]
        for event in ("SessionStart", "UserPromptSubmit")}}))
    for pid_offset, (session_id, name) in enumerate(((LIVE, "gateway work"),
                                                     (UNHOOKED, "old session"))):
        (claude / "sessions" / f"{pid_offset}.json").write_text(json.dumps({
            "pid": os.getpid(), "sessionId": session_id, "name": name,
            "startedAt": 1795814287120}))
    state = root / "state"
    (state / "sessions").mkdir(parents=True)
    (state / "sessions" / f"{LIVE}.json").write_text(json.dumps({
        "events": {"UserPromptSubmit": 3, "PostToolUse": 9},
        "injected": ["-home-x/memory/project_a.md"]}))
    write_jsonl(world.shadow_log, [
        {"id": "paste-a", "ts": now, "session_id": LIVE, "event": "UserPromptSubmit",
         "latency_ms": 50.0, "cue": "what is the gateway deploy order?\nBash: git status",
         "hits": [{"note_id": "-home-x/memory/project_a.md", "passes_gate": True,
                   "card": "none"}],
         "injected": ["-home-x/memory/project_a.md"]},
        {"ts": now, "session_id": LIVE, "event": "PostToolUse", "latency_ms": 70.0,
         "tool_name": "Bash", "cue": "what is the gateway deploy order?\nBash: ls calibration",
         "hits": [{"note_id": "-home-x/memory/project_b.md", "passes_gate": False}],
         "injected": []}])
    write_jsonl(state / "activity.jsonl", [
        {"ts": now, "activity": "extraction", "session_id": UNHOOKED, "status": "failed",
         "error": "LlmCallError: timed out", "cost_usd": 0.0},
        {"ts": now, "activity": "extraction", "session_id": LIVE, "status": "extracted",
         "episodes": 1, "items": {"correction": 2}, "cost_usd": 0.004, "seconds": 9.0}])
    write_jsonl(state / "redaction.jsonl", [
        {"ts": now, "session_id": LIVE, "status": "done", "files": [{"path": "x", "status": "ok"}]}])
    (state / "episode-extraction.err").write_text("Traceback\nOSError: disk full\n")


def test_status_shows_hooks_service_sessions_and_errors(world):
    sidecar_world(world)
    out = mem(world, "status")
    assert "ok   SessionStart     rebuilds the index when a note changed" in out
    assert "NO   PostToolUse      NOT INSTALLED: run scripts/install-hooks.sh" in out
    assert "Pasting into sessions is on" in out
    assert "Meaning search is down: service not running" in out
    assert "Open Claude sessions   1 connected, 1 need a restart" in out
    live = next(line for line in out.splitlines() if "gateway work" in line)
    assert live.split()[-2:] == ["12", "1"]
    assert "restart" in next(line for line in out.splitlines() if "old session" in line)
    assert "episode-extraction.err: OSError: disk full" in out
    status = mem_json(world, "status")
    assert status["service"]["running"] is False
    assert [h["event"] for h in status["hooks"] if h["installed"]] == [
        "SessionStart", "UserPromptSubmit"]


def test_timeline_lists_steps_in_order_and_explains_skipped_matches(world):
    sidecar_world(world)
    mem(world, "index", "--notes")
    out = mem(world, "timeline")
    assert 'PASTED           into "gateway work" (eeeeeeee): note project_a.md' in out
    assert "not pasted" not in out
    assert 'summary          FAILED "old session" (ffffffff): LlmCallError: timed out' in out
    assert "summarised       \"gateway work\" (eeeeeeee): 1 summaries (2 correction)" in out
    assert "index rebuilt    5 memory notes, 0 summary documents" in out
    assert 'scrubbed         "gateway work" (eeeeeeee): done, 1 files' in out
    searches = mem(world, "timeline", "--searches")
    assert "best note project_b.md, not pasted (match too weak)" in searches


ENDED = "dddddddd-1111-2222-3333-444444444444"


def test_sessions_lists_open_first_with_hook_and_counts(world):
    sidecar_world(world)
    state = world.projects.parent / "state"
    (state / "sessions" / f"{ENDED}.json").write_text(json.dumps({
        "cwd": "/home/x/src/hive", "events": {"PostToolUse": 4}, "injected": []}))
    out = mem(world, "sessions")
    lines = out.splitlines()
    assert lines[1] == "Sessions: 2 open, 1 connected   plus 1 ended in the last 1 day"
    rows = [line for line in lines[3:] if line.strip()]
    assert rows[0].startswith("connected") and "gateway work" in rows[0]
    assert rows[0].split()[-2:] == ["12", "1"]
    assert rows[1].startswith("restart") and "old session" in rows[1]
    assert "dddddddd" in rows[2] and "/home/x/src/hive" in rows[2]
    assert rows[2].split()[-2:] == ["4", "0"]
    listed = mem_json(world, "sessions")
    assert [s["session_id"] for s in listed["sessions"]] == [LIVE, UNHOOKED, ENDED]


def test_session_shows_pastes_and_misses_with_reasons(world, monkeypatch):
    from ccmem import hook

    monkeypatch.setattr(hook, "PROJECTS_ROOT", world.projects)
    sidecar_world(world)
    for query in ("gateway work", "gateway", "eeee", LIVE):
        out = mem(world, "session", query)
        assert out.splitlines()[0] == f"gateway work  {LIVE}"
    assert "open, connected, 12 searches, 1 paste" in out
    assert "Given from memory: 1 paste   1 other search found matches that were not pasted" in out
    assert "pasted note project_a.md, written " in out
    assert "(no card yet: pasted its description)  not recorded" in out
    assert 'after prompt "what is the gateway deploy order?"' in out
    assert "nothing pasted after" not in out
    assert "[memory recall:" not in out
    searches = mem(world, "session", "gateway", "--searches")
    assert "nothing pasted after Bash: ls calibration" in searches
    assert "best: note project_b.md, written " in searches and "(match too weak)" in searches
    full = mem(world, "session", "gateway", "--full")
    assert "│ [memory recall: project_a.md, written " in full
    assert "│ (no card yet) INV-4001 events gateway deploy order" in full
    assert f"│ [full note: {world.projects}/-home-x/memory/project_a.md]" in full
    assert "changed at" not in full
    with pytest.raises(MemError, match="no session matches"):
        mem(world, "session", "no-such-session")
    with pytest.raises(MemError, match="matches 2 sessions"):
        mem(world, "session", "o")


def test_session_says_when_the_note_changed_after_the_paste(world, monkeypatch):
    import os

    from ccmem import hook

    monkeypatch.setattr(hook, "PROJECTS_ROOT", world.projects)
    sidecar_world(world)
    note = world.projects / "-home-x" / "memory" / "project_a.md"
    later = note.stat().st_mtime + 3600
    os.utime(note, (later, later))
    full = mem(world, "session", "gateway", "--full")
    assert "changed at" in full and "not exactly what was pasted then" in full
    assert "│ (no card yet) INV-4001 events gateway deploy order" in full


def test_session_explains_already_shown_after_a_paste(world):
    sidecar_world(world)
    with world.shadow_log.open("a") as log:
        log.write(json.dumps({
            "ts": datetime.now(UTC).isoformat(), "session_id": LIVE, "event": "PostToolUse",
            "tool_name": "Read", "cue": "x\nRead: /a", "injected": [],
            "hits": [{"note_id": "-home-x/memory/project_a.md", "passes_gate": True}]}) + "\n")
    out = mem(world, "session", "gateway", "--searches")
    assert "nothing pasted after Read: /a" in out
    assert "best: note project_a.md" in out and "(already shown)" in out


def test_tail_prints_new_searches_pastes_and_steps(world):
    from ccmem import sessionlog
    from ccmem.cli import status_locations

    sidecar_world(world)
    where = status_locations(locations(world))
    printed: list[str] = []
    now = datetime.now(UTC).isoformat()

    def append_records(_seconds: float) -> None:
        with where.recall_log.open("a") as log:
            log.write(json.dumps({
                "ts": now, "session_id": LIVE, "event": "UserPromptSubmit",
                "cue": "calibrate the camera", "injected": ["-home-x/memory/project_b.md"],
                "hits": [{"note_id": "-home-x/memory/project_b.md", "passes_gate": True}]}) + "\n")
            log.write(json.dumps({
                "ts": now, "session_id": UNHOOKED, "event": "UserPromptSubmit", "cue": "other",
                "injected": [], "hits": [{"note_id": "-home-x/memory/project_c.md",
                                          "passes_gate": False}]}) + "\n")
        with where.activity_log.open("a") as log:
            log.write(json.dumps({"ts": now, "activity": "session_end", "session_id": LIVE,
                                  "reason": "prompt_input_exit"}) + "\n")

    sessionlog.tail(where, LIVE, printed.append, rounds=2, sleep=append_records)
    assert printed[0] == 'watching "gateway work" (eeeeeeee); Ctrl-C stops'
    assert len(printed) == 3
    assert 'PASTED note project_b.md' in printed[1]
    assert printed[1].endswith('after prompt "calibrate the camera"')
    assert 'session ended    "gateway work" (eeeeeeee) (prompt_input_exit)' in printed[2]
    everything: list[str] = []
    sessionlog.tail(where, None, everything.append, rounds=2, sleep=append_records)
    assert any("old session       no paste (match too weak): best note project_c.md  "
               'after prompt "other"' in line for line in everything)


def test_tail_prints_note_writes_background_jobs_and_scrubs(world):
    from ccmem import sessionlog
    from ccmem.cli import status_locations

    sidecar_world(world)
    where = status_locations(locations(world))
    now = datetime.now(UTC).isoformat()

    def append_records(_seconds: float) -> None:
        with where.activity_log.open("a") as log:
            for record in (
                {"activity": "note_written", "session_id": LIVE, "tool": "Write",
                 "note": "-home-x/memory/project_b.md"},
                {"activity": "memory_checked", "trigger": "note written", "checked": 1,
                 "merges": 0, "contradictions": 1, "resolved": 0, "cost_usd": 0.002,
                 "seconds": 0.4, "failures": []},
                {"activity": "outcomes_judged", "session_id": UNHOOKED, "used": 1,
                 "ignored": 2, "contradicted": 0, "cost_usd": 0.004, "seconds": 9,
                 "failures": []},
            ):
                log.write(json.dumps({"ts": now, **record}) + "\n")
        with where.scrub_log.open("a") as log:
            log.write(json.dumps({"ts": now, "session_id": LIVE, "status": "done",
                                  "files": [{"status": "redacted"}]}) + "\n")

    printed: list[str] = []
    sessionlog.tail(where, LIVE, printed.append, rounds=2, sleep=append_records)
    text = "\n".join(printed)
    assert 'note written     "gateway work" (eeeeeeee): Write -home-x/memory/project_b.md' in text
    assert "repeats checked  1 notes: 0 merged, 1 contradictions" in text
    assert 'scrubbed         "gateway work" (eeeeeeee): done, 1 files' in text
    assert "pastes judged" not in text
    everything: list[str] = []
    sessionlog.tail(where, None, everything.append, rounds=2, sleep=append_records)
    assert any('pastes judged    "old session" (ffffffff): 1 used, 2 ignored' in line
               for line in everything)


def test_live_printer_keeps_the_line_in_plain_text():
    from ccmem.ui.live import live_printer

    printed: list[str] = []
    emit = live_printer(PLAIN, printed.append)
    emit("    8:50 pm  PASTED after prompt \"x\": note a.md")
    emit("watching every connected session; Ctrl-C stops")
    assert printed == ['         8:50 pm  PASTED after prompt "x": note a.md',
                       "watching every connected session; Ctrl-C stops"]


def test_live_printer_fits_lines_to_the_terminal():
    from ccmem.ui.live import STAMP_COLUMN, live_printer

    printed: list[str] = []
    emit = live_printer(Ui(plain=True, width=60, terminal=True), printed.append)
    emit("12:13 pm  alice-4b         no paste (match too weak): best note a.md  after Bash: "
         "sed -n 40,100p src/mfa-handler.ts")
    emit("12:14 pm  alice-4b         PASTED note reference_cli_login.md (meaning 0.81)  "
         'after prompt "how do I log in to wrangler"')
    emit('12:15 pm  alice-4b         no paste (match too weak): best note a.md  after Bash: '
         'uv run pytest | grep -E "FAILED|passed" | head -40 | sort | uniq -c')
    [miss, paste, quoted_failure] = printed
    assert quoted_failure.endswith("...") and "\n" not in quoted_failure
    assert miss.endswith("...") and len(miss) == 60
    lines = paste.split("\n")
    assert len(lines) > 1 and all(len(line) <= 60 for line in lines)
    assert all(line.startswith(" " * (STAMP_COLUMN + 4)) for line in lines[1:])
    piped: list[str] = []
    live_printer(Ui(plain=True, width=60), piped.append)("12:13 pm  " + "x" * 80)
    assert piped == ["        12:13 pm  " + "x" * 80]


def test_help_lists_commands_in_plain_words(world):
    out = mem(world, "help")
    assert "ccm session <name>" in out and "ccm tail" in out and "ccm search <words>" in out
    assert "ccm explore" in out and "ccm try" in out and "ccm cost" in out
    assert out.startswith("ccm (also mem):")
    assert "BM25" not in out and "RRF" not in out and "FTS" not in out
