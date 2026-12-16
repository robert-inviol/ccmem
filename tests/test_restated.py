"""Summary items that restate a memory note: the check job asks the model with each item's
nearest notes and stores the answer, and the hook pastes the note instead of the item. The
model is a stub; episodes, notes and vectors live under tmp_path."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from test_relevance import PAST, decide, item_unit, signals, unit

from ccmem import activity, hook, llm, restated
from ccmem.activity import read_jsonl
from ccmem.relevance import UnitKind
from ccmem.vectors import open_store

REVIEW_NOTE = "-home-x/memory/feedback_review_style.md"
PUSH_NOTE = "-home-x/memory/feedback_no_push.md"
NOTES = {
    REVIEW_NOTE: "---\nname: pr-review-style\ndescription: review diffs directly\n---\n"
                 "Review PRs by reading the diff with gh, without the code-review skill.\n",
    PUSH_NOTE: "---\nname: no-push\ndescription: never push unasked\n---\n"
               "Never push without an explicit instruction.\n",
}
RESTATES = "Alice asked for the review without the code-review skill, reading the diff."
DIFFERENT = "The deploy runs the gateway before the analysers."


@pytest.fixture
def world(tmp_path: Path):
    projects = tmp_path / "projects"
    for note_id, text in NOTES.items():
        (projects / note_id).parent.mkdir(parents=True, exist_ok=True)
        (projects / note_id).write_text(text)
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    (episodes / f"{PAST}.json").write_text(json.dumps({"session_id": PAST, "episodes": [{
        "title": "PR review", "items": [{"kind": "decision", "text": RESTATES},
                                        {"kind": "dead_end", "text": DIFFERENT},
                                        {"kind": "fact", "text": "A fact is not checked."}]}]}))
    store = tmp_path / "vectors.sqlite"
    db = open_store(store)
    vectors = {REVIEW_NOTE: [1.0, 0.0], PUSH_NOTE: [0.0, 1.0]}
    for note_id, raw in vectors.items():
        db.execute("INSERT INTO unit VALUES (?,?,?,?,?)", (f"{note_id}#head", note_id, "head",
                   "x", np.asarray(raw, dtype=np.float32).tobytes()))
    for item in restated.lesson_items(episodes):
        key = item.unit_id.partition("#item:")[2]
        raw = [0.9, 0.1] if item.text.startswith("decision") else [0.1, 0.9]
        vector = (np.asarray(raw) / np.linalg.norm(raw)).astype(np.float32)
        doc_id = f"episodes/{PAST}/0-0-0.md"
        db.execute("INSERT INTO unit VALUES (?,?,?,?,?)", (f"{doc_id}#item:{key}", doc_id,
                   f"item:{key}", "x", vector.tobytes()))
    db.commit()
    db.close()
    return projects, episodes, store


def stub_model(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Answers that the review item restates the review note and nothing else does."""
    calls: list[str] = []

    def run_structured(system_prompt, stdin_text, schema, timeout=0):
        calls.append(stdin_text)
        blocks = stdin_text.split("\n\n=====\n\n")
        answers = [{"item": n, "restates": "feedback_review_style.md"
                    if "code-review skill" in block.split("\n", 1)[0] else "",
                    "reason": "stub"} for n, block in enumerate(blocks, 1)]
        return {"structured_output": {"answers": answers}, "usage": {}, "total_cost_usd": 0.001}

    monkeypatch.setattr(llm, "run_structured", run_structured)
    return calls


def test_lesson_items_are_checked_once_against_their_nearest_notes(world, monkeypatch):
    projects, episodes, store = world
    calls = stub_model(monkeypatch)
    run = restated.check_items(episodes, vectors_path=store, projects_root=projects)
    assert run.checked == 2 and not run.failures
    assert [(m.note_id, m.item_text) for m in run.matches] == [
        (REVIEW_NOTE, f"decision: {RESTATES}")]
    assert "A fact is not checked" not in calls[0]
    [logged] = [r for r in read_jsonl(activity.ACTIVITY_LOG) if r["activity"] == "restatements_checked"]
    assert logged["restated"] == 1 and REVIEW_NOTE in logged["matches"][0]
    again = restated.check_items(episodes, vectors_path=store, projects_root=projects)
    assert again.checked == 0 and len(calls) == 1
    unit_ids = [item.unit_id for item in restated.lesson_items(episodes)]
    assert restated.restated_notes(restated.RESTATED_PATH, unit_ids) == {unit_ids[0]: REVIEW_NOTE}


def answer_both(first: str):
    calls: list[str] = []

    def run_structured(system_prompt, stdin_text, schema, timeout=0):
        calls.append(stdin_text)
        return {"structured_output": {"answers": [
            {"item": 1, "restates": first, "reason": "stub"},
            {"item": 2, "restates": "", "reason": "stub"}][:stdin_text.count("Item ")]},
            "usage": {}, "total_cost_usd": 0}

    return calls, run_structured


def test_an_answer_naming_another_memory_note_is_asked_again_with_that_note(world, monkeypatch):
    projects, episodes, store = world
    monkeypatch.setattr(restated, "NEIGHBOURS", 1)
    calls, run_structured = answer_both("feedback_no_push.md")
    monkeypatch.setattr(llm, "run_structured", run_structured)
    run = restated.check_items(episodes, vectors_path=store, projects_root=projects)
    assert len(calls) == 2 and "Never push without" in calls[1]
    assert run.checked == 2 and not run.failures
    assert [m.note_id for m in run.matches] == [PUSH_NOTE]


def test_an_answer_naming_no_memory_note_is_a_failure(world, monkeypatch):
    projects, episodes, store = world
    monkeypatch.setattr(restated, "NEIGHBOURS", 1)
    calls, run_structured = answer_both("feedback_gone.md")
    monkeypatch.setattr(llm, "run_structured", run_structured)
    run = restated.check_items(episodes, vectors_path=store, projects_root=projects)
    assert len(calls) == 1 and run.checked == 1 and len(run.failures) == 1
    assert "nor one memory note" in run.failures[0] and not run.matches


def note_unit(note_id: str, probability: float) -> hook.UnitCandidate:
    return dataclasses.replace(unit(note_id, probability, doc_id=note_id),
                               signals=signals(kind=UnitKind.RULE))


def test_an_item_restating_a_note_gives_way_to_the_note(world, test_weights):
    projects = world[0]
    item = item_unit(RESTATES, probability=0.9, kind=UnitKind.DECISION)
    note = note_unit(REVIEW_NOTE, 0.2)
    decisions = decide([item, note], weights=test_weights)
    assert decisions == {item.unit_id: None, note.unit_id: hook.SkipReason.TOO_WEAK}
    hook.drop_restated_items([item, note], decisions, {item.unit_id: REVIEW_NOTE}, projects)
    assert decisions == {item.unit_id: hook.SkipReason.RESTATES_NOTE, note.unit_id: None}


def test_an_item_restating_a_note_that_is_gone_still_pastes(world, test_weights):
    projects = world[0]
    item = item_unit(RESTATES, probability=0.9, kind=UnitKind.DECISION)
    decisions = decide([item], weights=test_weights)
    hook.drop_restated_items([item], decisions, {item.unit_id: "-home-x/memory/gone.md"},
                             projects)
    assert decisions == {item.unit_id: None}
