"""What the hook pastes for a memory note: its whole card under the paste ceiling, one note
of a set of near copies, and the card writer. Notes, cards and logs live under tmp_path;
the model is replaced by a stub."""

import dataclasses
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from ccmem import cards, hook, llm
from ccmem.activity import LOCAL_ZONE, read_jsonl
from ccmem.build import build_index, no_summaries
from ccmem.cards import (
    Card,
    CardSource,
    CardStatus,
    content_hash,
    write_card,
    write_cards,
)
from ccmem.cli import Locations
from ccmem.lexical import LexicalIndex
from ccmem.meaning import MeaningHit, MeaningResult
from ccmem.notes import load_corpus, memory_folders
from ccmem.types import Cue
from ccmem.ui.commands import run as run_command
from ccmem.ui.theme import Ui
from ccmem.vectors import open_store

CD = "-home-x/memory/project_cd.md"
HEAT = "-home-x/memory/project_heat.md"
NOTES = {
    "project_cd.md": "---\nname: project-cd\ndescription: INV-2427 events-ingestion CD\n"
                     "metadata:\n  type: project\n---\nINV-2427 deploy order: contract first.\n",
    "project_heat.md": "---\nname: project-heat\ndescription: INV-3001 heat pump\n"
                       "metadata:\n  type: project\n---\nINV-3001 integer degrees only.\n",
}


@pytest.fixture
def projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    projects = tmp_path / "projects"
    memory = projects / "-home-x" / "memory"
    memory.mkdir(parents=True)
    for filename, text in NOTES.items():
        (memory / filename).write_text(text)
    monkeypatch.setattr(hook, "PROJECTS_ROOT", projects)
    return projects


def open_index(projects: Path, tmp_path: Path) -> LexicalIndex:
    notes, failures = load_corpus(projects, memory_folders(projects))
    assert not failures
    out = tmp_path / "index.sqlite"
    build_index(notes, out, [], summariser=no_summaries)
    return LexicalIndex.open_read_only(out)


def card_for(projects: Path, note_id: str, text: str, check: str = "") -> None:
    note_text = (projects / note_id).read_text()
    write_card(hook.CARDS_DIR, Card(note_id=note_id, content_hash=content_hash(note_text),
                                    card=text, check=check, kind="state", written="x"))


def recall(projects: Path, tmp_path: Path, prompt: str) -> hook.Recall:
    index = open_index(projects, tmp_path)
    try:
        return hook.recall(index, Cue(prompt=prompt), set(), "s", inject=True)
    finally:
        index.db.close()


# ------------------------------------------------------------------------ note cards


def test_note_pastes_its_card_check_age_and_file_path(projects, tmp_path):
    card_for(projects, CD, "Deploy the contract before the consumers.", "PR #711 merged?")
    three_days_ago = time.time() - 3 * 86400
    os.utime(projects / CD, (three_days_ago, three_days_ago))
    found = recall(projects, tmp_path, "where is INV-2427?")
    written = datetime.fromtimestamp(three_days_ago, LOCAL_ZONE).date().isoformat()
    assert found.additional_context() == (
        f"[memory recall: project_cd.md, written {written} (3 days ago)]\n"
        "Deploy the contract before the consumers.\n"
        "Check: PR #711 merged?\n"
        f"[full note: {projects / CD}]")
    assert found.pasted[0].card is CardStatus.CURRENT


def test_note_without_a_card_pastes_its_description_labelled(projects, tmp_path):
    found = recall(projects, tmp_path, "where is INV-2427?")
    lines = found.additional_context().split("\n")
    assert lines[1] == "(no card yet) INV-2427 events-ingestion CD"
    assert found.pasted[0].card is CardStatus.MISSING


def test_note_changed_since_its_card_pastes_its_description_labelled(projects, tmp_path):
    card_for(projects, CD, "An old card.")
    (projects / CD).write_text(NOTES["project_cd.md"] + "Now the consumers go first.\n")
    found = recall(projects, tmp_path, "where is INV-2427?")
    assert "An old card." not in found.additional_context()
    assert ("(no card for the note's latest change yet) INV-2427 events-ingestion CD"
            in found.additional_context())
    assert found.pasted[0].card is CardStatus.STALE


# -------------------------------------------------------------------------- budget


def test_a_note_over_the_paste_ceiling_is_skipped_never_cut(projects, tmp_path, monkeypatch,
                                                            test_weights):
    long_card = "word " * 180
    card_for(projects, CD, "Contract first. " + long_card.strip())
    card_for(projects, HEAT, "Integer degrees. " + long_card.strip())
    monkeypatch.setattr(hook, "load_weights",
                        lambda: dataclasses.replace(test_weights, ceiling_chars=1200))
    found = recall(projects, tmp_path, "INV-2427 and INV-3001")
    assert len(found.pasted) == 1
    pasted = found.pasted[0]
    assert long_card.strip() in pasted.text and "[...]" not in pasted.text
    skipped = [c for c in found.candidates if c.skipped is hook.SkipReason.NO_ROOM]
    assert [c.doc_id for c in skipped] == [HEAT if pasted.doc_id == CD else CD]
    assert len(found.additional_context()) <= 1200


def test_two_notes_paste_with_a_blank_line_between(projects, tmp_path):
    card_for(projects, CD, "Contract first.")
    card_for(projects, HEAT, "Integer degrees.")
    found = recall(projects, tmp_path, "INV-2427 and INV-3001")
    assert len(found.pasted) == 2
    assert found.additional_context() == "\n\n".join(c.text for c in found.pasted)


# ------------------------------------------------------------------------ near copies


WRANGLER = ("---\nname: {name}\ndescription: INV-2427 wrangler login {where}\n"
            "metadata:\n  type: reference\n---\nINV-2427 wrangler login uses port 8976.\n")


NEAR_IDS = ("-home-x/memory/reference_wrangler.md",
            "-workspaces-a/memory/wrangler_devcontainer.md",
            "-workspaces-b/memory/wrangler_devcontainer.md")


def near_copy_world(projects: Path, tmp_path: Path) -> Path:
    """The same wrangler note in the home folder and in two project folders, the project
    copies near in meaning to the home note, plus the two notes of NOTES far from all."""
    store = tmp_path / "vectors.sqlite"
    raw = {"-home-x/memory/reference_wrangler.md": [1.0, 0.0, 0.0],
           "-workspaces-a/memory/wrangler_devcontainer.md": [1.0, 0.2, 0.0],
           "-workspaces-b/memory/wrangler_devcontainer.md": [1.0, 0.0, 0.25],
           CD: [0.0, 1.0, 0.0], HEAT: [0.0, 0.0, 1.0]}
    for note_id in raw:
        folder, filename = note_id.rsplit("/", 1)
        (projects / folder).mkdir(parents=True, exist_ok=True)
        if not (projects / note_id).exists():
            (projects / note_id).write_text(WRANGLER.format(name=filename[:-3], where=folder))
    db = open_store(store)
    for note_id, vector in raw.items():
        unit = np.asarray(vector, dtype=np.float32)
        unit /= np.linalg.norm(unit)
        db.execute("INSERT INTO unit VALUES (?,?,?,?,?)",
                   (f"{note_id}#head", note_id, "head", "x", unit.tobytes()))
    db.commit()
    db.close()
    return store


def recall_near(projects: Path, tmp_path: Path, prompt: str, store: Path,
                shown: set[str] = frozenset(), own_folder: str | None = None) -> hook.Recall:
    """Every note close in meaning to the prompt, so each pastes unless it is a near copy."""
    hits = [MeaningHit(doc_id=note_id, similarity=0.9, unit="head", card_similarity=None)
            for note_id in (*NEAR_IDS, CD, HEAT)]
    meaning = hook.MeaningOutcome(hook.MeaningState.OK, MeaningResult(hits=hits, ms=0.0))
    index = open_index(projects, tmp_path)
    try:
        return hook.recall(index, Cue(prompt=prompt), set(shown), "s", inject=True,
                           meaning=meaning, own_folder=own_folder, vectors_path=store)
    finally:
        index.db.close()


def test_one_note_of_a_set_of_near_copies_pastes_the_sessions_own_first(projects, tmp_path):
    store = near_copy_world(projects, tmp_path)
    copies = set(NEAR_IDS)
    for own in ("-home-x/memory", "-workspaces-a/memory", "-workspaces-b/memory"):
        found = recall_near(projects, tmp_path, "INV-2427 wrangler login", store,
                            own_folder=own)
        pasted = [c.doc_id for c in found.pasted]
        assert [p for p in pasted if p in copies] == [
            next(c for c in copies if c.startswith(own + "/"))]
        skipped = {c.doc_id: c.skipped for c in found.candidates if c.doc_id in copies}
        assert sorted(v for v in skipped.values() if v) == [hook.SkipReason.NEAR_COPY] * 2
        assert CD in pasted
        if own == "-home-x/memory":
            assert HEAT in pasted
        else:
            [heat] = [c for c in found.candidates if c.doc_id == HEAT]
            assert heat.skipped is hook.SkipReason.OTHER_PROJECT


def test_a_near_copy_of_a_note_already_in_context_is_not_pasted(projects, tmp_path):
    store = near_copy_world(projects, tmp_path)
    found = recall_near(projects, tmp_path, "INV-2427 wrangler login", store,
                        shown={"-home-x/memory/reference_wrangler.md"},
                        own_folder="-home-x-src-a/memory")
    assert sorted(c.doc_id for c in found.pasted) == [CD, HEAT]


def test_notes_far_apart_in_meaning_all_paste(projects, tmp_path):
    store = near_copy_world(projects, tmp_path)
    found = recall_near(projects, tmp_path, "INV-2427 and INV-3001", store,
                        shown=set(NEAR_IDS))
    assert sorted(c.doc_id for c in found.pasted) == [CD, HEAT]


def test_memory_folder_of_a_working_directory():
    assert hook.memory_folder_of("/home/vscode") == "-home-vscode/memory"
    assert hook.memory_folder_of("/workspaces/acme.bot") == "-workspaces-acme-bot/memory"


# ---------------------------------------------------------------------- card writer


def stub_model(monkeypatch: pytest.MonkeyPatch, fail: set[str] = frozenset()) -> list[str]:
    calls: list[str] = []

    def run_structured(system_prompt, stdin_text, schema, timeout=0):
        calls.append(stdin_text)
        if any(name in stdin_text for name in fail):
            raise llm.LlmCallError("stub failure")
        title = stdin_text.split("Title: ", 1)[1].split("\n", 1)[0]
        return {"structured_output": {"card": f"card for {title}", "check": "", "kind": "state"},
                "usage": {"input_tokens": 10, "output_tokens": 5}, "total_cost_usd": 0.001}

    monkeypatch.setattr(llm, "run_structured", run_structured)
    return calls


def sources(projects: Path) -> list[CardSource]:
    memory = projects / "-home-x" / "memory"
    return [CardSource(note_id=f"-home-x/memory/{name}", path=memory / name,
                       name=name.removesuffix(".md"), description="") for name in NOTES]


def test_cards_are_rewritten_only_when_the_note_changes(projects, tmp_path, monkeypatch):
    calls = stub_model(monkeypatch)
    cards_dir, cache = tmp_path / "cards", tmp_path / "cache"
    first = write_cards(sources(projects), cards_dir, cache)
    assert (first.written, first.unchanged, len(calls)) == (2, 0, 2)
    assert cards.read_card(cards_dir, CD).card == "card for project_cd"
    again = write_cards(sources(projects), cards_dir, cache)
    assert (again.written, again.unchanged, len(calls)) == (0, 2, 2)
    (projects / CD).write_text(NOTES["project_cd.md"] + "Consumers first now.\n")
    changed = write_cards(sources(projects), cards_dir, cache)
    assert (changed.written, changed.unchanged, len(calls)) == (1, 1, 3)
    assert "Consumers first now." in calls[-1]
    assert changed.cost_usd == pytest.approx(0.001)


def test_card_input_is_redacted_and_failures_and_orphans_are_counted(projects, tmp_path,
                                                                       monkeypatch):
    from test_hook import GH

    (projects / CD).write_text(NOTES["project_cd.md"] + f"token {GH}\n")
    calls = stub_model(monkeypatch, fail={"project_heat"})
    cards_dir = tmp_path / "cards"
    write_card(cards_dir, Card(note_id="-home-x/memory/gone.md", content_hash="x", card="c",
                               check="", kind="state", written="x"))
    result = write_cards(sources(projects), cards_dir, tmp_path / "cache")
    assert all(GH not in call for call in calls)
    assert list(result.failures) == [HEAT] and result.written == 1 and result.removed == 1
    assert cards.read_card(cards_dir, "-home-x/memory/gone.md") is None


def run(argv: list[str], locations: Locations) -> str:
    return run_command(argv, locations, Ui(plain=True, width=120))


def test_card_run_is_logged_and_shown_in_contents_background_and_timeline(projects, tmp_path,
                                                                         monkeypatch):
    stub_model(monkeypatch, fail={"project_heat"})
    state = tmp_path / "state"
    locations = Locations(
        notes_index=tmp_path / "index.sqlite", projects_root=projects, state_dir=state,
        claude_home=tmp_path / "claude", episodes_dir=tmp_path / "episodes",
        sessions_index=tmp_path / "sessions.sqlite", shadow_log=state / "shadow.jsonl",
        cards_dir=tmp_path / "cards", card_cache=tmp_path / "cache",
        data_dir=tmp_path / "data", share_dir=tmp_path / "share",
        vectors=tmp_path / "vectors.sqlite")
    out = run(["cards"], locations)
    assert out.startswith("2 memory notes: 1 cards written, 0 unchanged, 0 removed, 1 failed")
    assert f"FAILED {HEAT}: stub failure" in out
    assert f"NO CURRENT CARD (1; the hook pastes their description)\n  {HEAT} (no card)" in out
    assert "card for project-cd" in run(["cards", "--all"], locations)
    (record,) = [r for r in read_jsonl(state / "activity.jsonl")
                 if r["activity"] == "cards_written" and r["written"]]
    assert record["reason"] == "by hand" and record["failed"] == 1
    assert record["cost_usd"] == pytest.approx(0.001)
    (state / "activity.jsonl").write_text(json.dumps(
        {**record, "ts": datetime.now(UTC).isoformat()}) + "\n")
    contents = run(["contents"], locations)
    assert "cards: 1 current, 0 changed since their card, 1 without one" in contents
    background = run(["background"], locations)
    row = next(line for line in background.splitlines() if line.startswith("note cards written"))
    assert row.split()[3:5] == ["1", "1"] and "$0.001" in row and "1 card" in row
    assert f"note cards written  {HEAT}: stub failure" in background
    timeline = run(["timeline"], locations)
    assert "cards written    1 new or changed, 0 unchanged, 0 removed, 1 FAILED: " in timeline
