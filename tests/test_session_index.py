"""Session index tests over fixture transcripts in a temp directory, never ~/.claude."""

import sqlite3
from pathlib import Path

import pytest

from memfixtures import AGENT, GH, S1, S2, UNPERSISTED, World, make_world
from ccmem import redact
from ccmem.session_index import (
    Relation,
    SessionBuildReport,
    build,
    notes_in_command,
    prompt_text,
    tool_relations,
)


@pytest.fixture(autouse=True)
def hmac_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(redact.KEY_FILE_ENV, str(tmp_path / "keydir" / "hmac.key"))


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


def run_build(world: World, workers: int = 1) -> SessionBuildReport:
    return build(projects_root=world.projects, out_path=world.sessions_index,
                 shadow_log=world.shadow_log, notes_index=world.notes_index, workers=workers)


def links(world: World) -> dict[tuple[str, str, str], int]:
    db = sqlite3.connect(world.sessions_index)
    rows = db.execute("SELECT note_id, session_id, relation, count FROM note_session")
    return {(note.rsplit("/", 1)[-1], session, relation): count
            for note, session, relation, count in rows}


def session_row(world: World, session_id: str) -> dict:
    db = sqlite3.connect(world.sessions_index)
    db.row_factory = sqlite3.Row
    return dict(db.execute("SELECT * FROM session WHERE session_id = ?", (session_id,)).fetchone())


def test_relations_of_each_type(world):
    run_build(world)
    assert links(world) == {
        ("project_a.md", S1, Relation.WROTE): 1,
        ("project_a.md", S1, Relation.MENTIONED): 1,
        ("project_b.md", S1, Relation.EDITED): 2,
        ("project_b.md", AGENT, Relation.READ): 1,
        ("project_b.md", AGENT, Relation.MENTIONED): 1,
        ("project_b.md", S2, Relation.MENTIONED): 1,
        ("project_c.md", S1, Relation.READ): 1,
        ("project_c.md", S1, Relation.RECALLED): 2,
        ("project_c.md", UNPERSISTED, Relation.RECALLED): 1,
        ("project_d.md", S1, Relation.READ): 1,
        ("feedback_z.md", S2, Relation.READ): 1,
    }


def test_entity_in_more_than_three_notes_is_not_a_mention(world):
    run_build(world)
    db = sqlite3.connect(world.sessions_index)
    assert db.execute("SELECT count(*) FROM entity_session WHERE value = 'INV-4009' "
                      "AND session_id = ?", (S1,)).fetchone() == (1,)
    assert not any(note in ("project_c.md", "project_d.md") and relation == Relation.MENTIONED
                   for note, _, relation in links(world))


def test_session_metadata(world):
    run_build(world, workers=2)
    row = session_row(world, S1)
    assert row["title"] == "gateway deploy order"
    assert row["ai_title"] == "Ticket work"
    assert row["cwd"] == "/home/x/src/hive"
    assert row["git_branch"] == "main"
    assert row["prompts"] == 2
    assert row["tool_calls"] == 7
    assert row["first_ts"] == "2026-11-27T23:01:00.000Z"
    assert row["last_ts"] == "2026-11-28T00:05:00.000Z"
    assert row["is_subagent"] == 0
    agent = session_row(world, AGENT)
    assert agent["is_subagent"] == 1
    assert agent["parent_session_id"] == S1
    assert agent["title"] == "Review B"


def test_first_prompt_skips_harness_and_is_redacted(world):
    run_build(world)
    first = session_row(world, S1)["first_prompt"]
    assert first.startswith("please check INV-4001")
    assert GH not in first
    assert "[REDACTED:" in first
    db = sqlite3.connect(world.sessions_index)
    dump = "\n".join(db.iterdump())
    assert GH not in dump
    assert "INV-4003" not in dump


def test_strong_entities_per_session(world):
    run_build(world)
    db = sqlite3.connect(world.sessions_index)
    rows = set(db.execute("SELECT kind, value, source FROM entity_session WHERE session_id = ?",
                          (S1,)))
    assert rows == {
        ("ticket", "INV-4001", "prompt"), ("ticket", "INV-4009", "prompt"),
        ("pr", "#811", "pr_link"), ("pr", "acme-hive#811", "pr_link"),
    }


def test_incremental_rebuild_skips_unchanged_files(world):
    first = run_build(world)
    assert (first.transcripts, first.scanned) == (3, 3)
    before = links(world)
    again = run_build(world)
    assert (again.scanned, again.skipped, again.removed) == (0, 3, 0)
    assert links(world) == before
    s2 = world.projects / "-home-y" / f"{S2}.jsonl"
    s2.write_text(s2.read_text() + '{"type":"user","message":{"content":"more on INV-4001"},'
                  '"timestamp":"2026-11-02T01:00:00.000Z"}\n')
    changed = run_build(world)
    assert (changed.scanned, changed.skipped) == (1, 2)
    assert ("project_a.md", S2, Relation.MENTIONED) in links(world)
    (world.projects / "-home-x" / S1 / "subagents" / f"{AGENT}.jsonl").unlink()
    removed = run_build(world)
    assert removed.removed == 1
    assert not any(session == AGENT for _, session, _ in links(world))


def test_prompt_text_drops_harness_tool_results_and_interruptions():
    def record(content, **extra):
        return {"type": "user", "message": {"content": content}, **extra}

    assert prompt_text(record("fix INV-1")) == "fix INV-1"
    assert prompt_text(record([{"type": "text", "text": "pasted"}])) == "pasted"
    assert prompt_text(record("<cross-session-message from=x>hi</cross-session-message>")) is None
    assert prompt_text(record("<command-name>/clear</command-name>")) is None
    assert prompt_text(record("[SYSTEM NOTIFICATION] done")) is None
    assert prompt_text(record("[Request interrupted by user]")) is None
    assert prompt_text(record("skill body", isMeta=True)) is None
    assert prompt_text(record([{"type": "tool_result", "content": "x"}])) is None


def test_tool_relations_and_command_parsing():
    known = frozenset({"-home-x/memory/a.md", "-home-y/memory/b.md"})
    root = "/home/vscode/.claude/projects"
    assert tool_relations("Write", {"file_path": f"{root}/-home-x/memory/a.md"}, known) == [
        ("-home-x/memory/a.md", Relation.WROTE)]
    assert tool_relations("MultiEdit", {"file_path": f"{root}/-home-x/memory/a.md"}, known) == [
        ("-home-x/memory/a.md", Relation.EDITED)]
    assert tool_relations("Read", {"file_path": f"{root}/-home-x/memory/MEMORY.md"}, known) == []
    assert tool_relations("Read", {"file_path": "/home/x/src/repo/memory/a.md"}, known) == []
    assert notes_in_command("sed -n 1,5p ~/.claude/projects/-home-x/memory/a.md", known) == [
        "-home-x/memory/a.md"]
    assert notes_in_command("cd ~/.claude/projects/-home-y/memory && head b.md", known) == [
        "-home-y/memory/b.md"]
    assert notes_in_command("ls ~/.claude/projects/-home-x/memory/", known) == []
    assert notes_in_command("grep x ~/.claude/projects/-home-x/memory/*.md", known) == []
