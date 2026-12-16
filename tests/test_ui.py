"""The `mem` views over a fixture world: what is in memory, how it was used (with usefulness
outcomes and disputes), background work, cost, speed, redaction, the overview, trying the
search, colour handling and the explorer app."""

import asyncio
import io
import json
import re
from datetime import datetime
from pathlib import Path

import pytest
from test_cli import LIVE, PLAIN, locations, mem, mem_json, sidecar_world, world  # noqa: F401

from ccmem import usefulness
from ccmem.activity import LOCAL_ZONE
from ccmem.ui.commands import places_of, run
from ccmem.ui.theme import Ui
from ccmem.usefulness import JudgedBy, Judgement, Outcome, record_judgements

NOTE_A = "-home-x/memory/project_a.md"
SECRET_PREVIEW = "hunter2-preview"


def now() -> str:
    return datetime.now(LOCAL_ZONE).isoformat(timespec="seconds")


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in records)


@pytest.fixture
def used_world(world):  # noqa: F811
    """ccmem world plus a usefulness judgement that found the pasted note wrong."""
    sidecar_world(world)
    record_judgements(usefulness.USEFULNESS_PATH, [Judgement(
        paste_id="paste-a", unit_id=NOTE_A, session_id=LIVE, paste_ts=now(),
        outcome=Outcome.CONTRADICTED, reason="the gateway order changed in PR 900",
        evidence_uuid="", judged_by=JudgedBy.MODEL, judged_at=now())])
    return world


@pytest.fixture
def projects_root(world, monkeypatch):  # noqa: F811
    from ccmem import hook

    monkeypatch.setattr(hook, "PROJECTS_ROOT", world.projects)


# --------------------------------------------------------------------------- contents


def test_contents_counts_notes_by_kind_summaries_and_stores(world):  # noqa: F811
    root = world.projects.parent
    (root / "episodes").mkdir()
    (root / "episodes" / "s1.json").write_text(json.dumps({"session_id": "s1", "episodes": [{
        "started": now(), "title": "t", "goal": "g", "outcome": "o",
        "items": [{"kind": "fact", "text": "a"}, {"kind": "decision", "text": "b"}]}]}))
    backup = root / "share" / "redaction-backups" / "20261127T233042Z" / "projects"
    backup.mkdir(parents=True)
    (backup / "t.jsonl").write_text("x" * 2000)
    out = mem(world, "contents")
    assert "Memory notes: 5" in out
    assert "1 rules  0 references  4 project state" in out
    assert "Session summaries: 1   from 1 of 1 sessions read" in out
    assert "1 fact  1 decision  0 correction  0 dead end  0 open thread" in out
    assert "cards: 0 current, 0 changed since their card, 5 without one" in out
    backups = next(line for line in out.splitlines() if line.startswith("redaction backups"))
    assert "2.0 KB" in backups
    assert "redaction backups hold the original secrets in plain text: mem redaction" in out
    data = mem_json(world, "contents")
    assert {k["kind"]: k["count"] for k in data["notes"]} == {
        "rule": 1, "reference": 0, "state": 4}
    assert data["growth"][-1]["new_summaries"] == 1


# --------------------------------------------------------------------------- usage


def test_usage_shows_pastes_outcomes_and_disputes(used_world):
    out = mem(used_world, "usage")
    assert "2 searches in 1 session; 1 memory pasted into 1 session" in out
    assert "0 used  0 ignored  1 contradicted" in out
    pasted = next(line for line in out.splitlines() if line.startswith("project_a.md (disputed)"))
    assert pasted.split()[2:7] == ["1", "1", "0", "0", "1"]
    assert "1 strong match" not in out
    typed = next(line for line in out.splitlines() if line.startswith("typed prompt"))
    assert typed.split()[-2:] == ["1", "1"]
    data = mem_json(used_world, "usage")
    assert data["outcomes"] == {"used": 0, "ignored": 0, "contradicted": 1}
    assert [m["document_id"] for m in data["disputed"]] == [NOTE_A]


def test_usage_says_not_recorded_without_outcomes(world):  # noqa: F811
    sidecar_world(world)
    out = mem(world, "usage")
    assert "not recorded: no usefulness outcome was logged in this window" in out
    assert mem_json(world, "usage")["outcomes"] is None


def test_session_and_note_show_the_outcome_and_dispute(used_world, projects_root):
    out = mem(used_world, "session", "gateway", "--details")
    assert "(no card yet: pasted its description)  contradicted" in out
    assert "why contradicted: the gateway order changed in PR 900" in out
    assert "relevance probability: not recorded" in out
    note = mem(used_world, "note", "project_a")
    assert re.search(r"^helped +0 used, 0 ignored, 1 contradicted$", note, re.MULTILINE)
    assert re.search(r"^disputed +the gateway order changed in PR 900$", note, re.MULTILINE)


# --------------------------------------------------------------------------- background, cost, speed


def test_background_groups_jobs_with_failures(world):  # noqa: F811
    sidecar_world(world)
    out = mem(world, "background")
    summaries = next(line for line in out.splitlines() if line.startswith("sessions summarised"))
    assert summaries.split()[2:4] == ["2", "1"] and "$0.004" in summaries
    assert "1 summary" in summaries
    assert "transcripts scrubbed" in out
    assert "sessions summarised  LlmCallError: timed out" in out
    data = mem_json(world, "background")
    assert {j["name"] for j in data["jobs"]} == {"sessions summarised", "transcripts scrubbed"}


def test_cost_reads_every_cached_answer_and_the_reuse(world):  # noqa: F811
    cache = world.projects.parent / "data" / "cache"
    for folder, cost in (("episodes", 0.5), ("cards", 0.25), ("cards", 0.25)):
        (cache / folder).mkdir(parents=True, exist_ok=True)
        (cache / folder / f"{len(list((cache / folder).iterdir()))}.json").write_text(json.dumps({
            "structured_output": {}, "total_cost_usd": cost,
            "usage": {"input_tokens": 2, "cache_read_input_tokens": 1000,
                      "cache_creation_input_tokens": 3000, "output_tokens": 500}}))
    append_jsonl(world.projects.parent / "state" / "activity.jsonl", [
        {"ts": now(), "activity": "extraction", "session_id": LIVE, "calls": 2, "cached": 3,
         "cost_usd": 0.5}])
    out = mem(world, "cost")
    assert "Haiku spend: $1.00 in total   3 paid calls" in out
    cards = next(line for line in out.splitlines() if line.startswith("note cards"))
    assert cards.split()[2:4] == ["2", "$0.500"]
    assert "extraction: 2 paid calls, 3 answered from the cache" in out
    assert mem_json(world, "cost")["days"][-1]["calls"] == 3


def test_speed_splits_hook_time_by_event(world):  # noqa: F811
    sidecar_world(world)
    out = mem(world, "speed")
    prompt = next(line for line in out.splitlines() if line.startswith("after a prompt"))
    assert prompt.split()[3:5] == ["1", "50"]
    tool = next(line for line in out.splitlines() if line.startswith("after a tool call"))
    assert tool.split()[4:6] == ["1", "70"]
    data = mem_json(world, "speed")
    assert [t["hook_typical"] for t in data["by_event"]] == [50.0, 70.0]


# --------------------------------------------------------------------------- redaction


def test_redaction_counts_kinds_and_backups_without_secret_values(world):  # noqa: F811
    root = world.projects.parent
    append_jsonl(root / "state" / "redaction.jsonl", [
        {"ts": now(), "session_id": LIVE, "status": "done", "files": [
            {"relative": "projects/a.jsonl", "status": "redacted", "redactions": 3,
             "changed_lines": 2, "residual_findings": 0},
            {"relative": "projects/b.jsonl", "status": "failed: Permission denied",
             "redactions": 0, "changed_lines": 0, "residual_findings": 0}]}])
    findings = [{"file": "projects/a.jsonl", "rule_id": "github-token", "tier": "secret",
                 "hmac8": "0e6b6a96", "preview": SECRET_PREVIEW, "running_session": False},
                {"file": "projects/b.jsonl", "rule_id": "github-token", "tier": "secret",
                 "hmac8": "1f2e3d4c", "preview": SECRET_PREVIEW, "running_session": True},
                {"file": "projects/b.jsonl", "rule_id": "jwt", "tier": "secret",
                 "hmac8": "9a8b7c6d", "preview": SECRET_PREVIEW, "running_session": True}]
    append_jsonl(root / "data" / "redaction-findings.jsonl", findings)
    (root / "data" / "apply-run.jsonl").write_text(
        json.dumps({"backup_dir": "/b", "files": {"redacted": 1, "skipped": 4}}, indent=2) + "\n"
        + json.dumps({"relative": "projects/a.jsonl", "status": "redacted", "redactions": 7,
                      "changed_lines": 5, "residual_findings": 0}) + "\n")
    backup = root / "share" / "redaction-backups"
    (backup / "20261127T233042Z" / "projects").mkdir(parents=True)
    (backup / "20261127T233042Z" / "projects" / "a.jsonl").write_text("y" * 1500)
    (backup / f"20261128T001115Z-session-end-{LIVE}").mkdir()
    out = mem(world, "redaction")
    assert "files             1 changed, 0 already clean, 1 failed" in out
    assert "secrets replaced  3 on 2 lines" in out
    assert "failed projects/b.jsonl: failed: Permission denied" in out
    assert "secrets replaced  7 on 5 lines" in out
    assert "4 files of sessions that were running" in out
    github = next(line for line in out.splitlines() if line.startswith("github-token"))
    assert github.split()[1:4] == ["secret", "2", "2"]
    assert "Backups: 1.5 KB" in out
    assert "session end, eeeeeeee" in out
    rendered = out + mem(world, "redaction", "--json")
    assert SECRET_PREVIEW not in rendered and "0e6b6a96" not in rendered


# --------------------------------------------------------------------------- overview


def test_overview_says_what_needs_attention(world):  # noqa: F811
    sidecar_world(world)
    out = mem(world)
    assert "Not fully working.  Hooks in 2 of 5 events, pasting on, meaning search DOWN." in out
    assert "1 of 2 open sessions connected; 1 need a restart" in out
    assert "! hook not installed for PreToolUse, PostToolUse, SessionEnd" in out
    assert "! meaning search is down" in out
    assert "! 1 background job failed this week: mem background" in out
    assert "! episode-extraction.err: OSError: disk full" in out
    assert "! 1 open session started before the hook" in out
    assert "searches    0 0 0 0 0 0 2  2" in out
    assert "\x1b[" not in out
    data = mem_json(world, "overview")
    assert data["usage"]["per_day"][-1]["pastes"] == 1


# --------------------------------------------------------------------------- try


def test_try_shows_every_candidate_and_the_pasted_text(world, projects_root):  # noqa: F811
    out = mem(world, "try", "gateway", "deploy", "order", "INV-4001")
    assert "Meaning search is down (service not running" in out
    assert "searched  gateway deploy order INV-4001" in out
    assert "Would paste 1" in out
    assert "+  project_a.md" in out
    assert "pasted; a ticket, PR or name in the prompt matches" in out
    assert "[memory recall: project_a.md" in out
    assert "relevance" not in out
    details = mem(world, "try", "gateway", "deploy", "order", "INV-4001", "--details")
    assert "probability" in details and "(strong)" in details
    data = mem_json(world, "try", "gateway deploy order INV-4001")
    assert data["candidates"][0]["pasted"] is True
    assert data["pasted_text"].startswith("[memory recall: project_a.md")


# --------------------------------------------------------------------------- colour


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_colour_on_a_terminal_and_plain_with_no_color_or_a_pipe(world, monkeypatch):  # noqa: F811
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert Ui.for_stream(Terminal()).plain is False
    assert Ui.for_stream(io.StringIO()).plain is True
    monkeypatch.setenv("NO_COLOR", "1")
    assert Ui.for_stream(Terminal()).plain is True
    sidecar_world(world)
    coloured = run(["status"], locations(world), Ui(plain=False, width=120))
    assert "\x1b[" in coloured and "●" in coloured
    assert "\x1b[" not in mem(world, "status")


# --------------------------------------------------------------------------- explorer


def test_explorer_browses_sessions_pastes_and_tries_a_search(used_world, projects_root):
    from textual.widgets import DataTable, Static

    from ccmem.sessionlog import LogSources
    from ccmem.ui.explore import MemExplorer

    sources = LogSources.read(places_of(locations(used_world)).status)

    async def drive() -> tuple[int, str, str, str]:
        app = MemExplorer(sources)
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause()
            sessions = app.query_one("#session-list", DataTable)
            rows = sessions.row_count
            app.open_session(LIVE)
            await pilot.pause()
            detail = PLAIN.render([app.query_one("#paste-detail", Static).content])
            await pilot.press("2")
            await pilot.press(*"gateway deploy order INV-4001", "enter")
            await pilot.pause()
            tried = PLAIN.render([app.query_one("#try-output", Static).content])
            await pilot.press("ctrl+r")
            await pilot.pause()
            reset = PLAIN.render([app.query_one("#try-output", Static).content])
        return rows, detail, tried, reset

    rows, detail, tried, reset = asyncio.run(drive())
    assert rows == 2
    assert "project_a.md" in detail and "contradicted" in detail and "[memory recall:" in detail
    assert "Would paste 1" in tried and "project_a.md" in tried
    assert reset.startswith("Started over")



# ---------------------------------------------------------------------- memory check


def test_overview_and_status_count_merges_and_open_contradictions(world):  # noqa: F811
    sidecar_world(world)
    dedupe_dir = world.projects.parent / "data" / "dedupe"
    merge = {"kind": "merge", "merge_id": "20261129T150000-abc123", "ts": now(),
             "trigger": "backlog", "relation": "overlap",
             "survivor": "-home-x/memory/reference_cli_login.md",
             "absorbed": [{"note_id": "-home-x/memory/reference_cli_login_port.md"},
                          {"note_id": "-home-y/memory/devcontainer_cli_login.md"}]}
    append_jsonl(dedupe_dir / "merges.jsonl", [merge, {**merge, "merge_id": "m2",
                                                       "absorbed": [{"note_id": "a/memory/b.md"}]},
                                               {"kind": "undo", "merge_id": "m2", "pairs": []}])
    append_jsonl(dedupe_dir / "contradictions.jsonl", [
        {"kind": "open", "pair_id": "p1", "notes": ["-home-x/memory/heat_a.md",
                                                    "-home-x/memory/heat_b.md"],
         "reason": "whole degrees against half degrees", "ts": now()}])
    out = mem(world)
    assert "2 repeated notes merged away, 1 contradictions open" in out
    assert "! 1 pair of notes contradict each other and paste as disputed: mem dedupe --list" \
        in out
    status = mem(world, "status")
    assert ("Repeated and contradicting notes   1 merge (2 notes absorbed), 1 undone, "
            "1 contradictions open; mem dedupe --list") in status
    assert "kept -home-x/reference_cli_login.md  absorbed " \
           "-home-x/reference_cli_login_port.md, -home-y/devcontainer_cli_login.md" \
        in status
    assert ("-home-x/heat_a.md vs -home-x/heat_b.md: whole degrees against half degrees"
            in status)
    assert "a/memory/b.md" not in status and "a/b.md" not in status


def test_try_keeps_a_long_note_name_on_its_own_row():
    from ccmem.ui.tryout import Candidate, TryResult, render_try

    name = "reference_cli_login_port_and_its_callback.md"
    candidate = Candidate(document_id=f"-home-x/memory/{name}", title=name, pasted=True,
                          why="pasted", similarity=0.78, keyword_per_word=3.3,
                          strong_name_match=False, names_matched=[], fused_score=0.5,
                          relevance=0.83, reasons=["its document is close in meaning 0.78"],
                          items=[])
    out = Ui(plain=True, width=100).render(render_try(
        TryResult(prompt="how do I log in to wrangler", tool_calls=[], meaning="ok",
                  candidates=[candidate], pasted_text=None), Ui(plain=True, width=100), False))
    row = next(line for line in out.splitlines() if line.startswith("+"))
    assert name in row
    assert "note" not in row.split()
