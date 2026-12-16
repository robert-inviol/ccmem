"""The memory check: write-time merges, contradictions marked without a merge, MEMORY.md
lines, grouping in the backlog pass, undo, the loop guard and the `mem dedupe` command.
Every test runs on a projects root in a temp directory with a fake Haiku."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from ccmem import cards, dedupe, llm, usefulness
from ccmem.cli import Locations
from ccmem.dedupe import DedupePlaces, Relation
from ccmem.ui import commands
from ccmem.ui.theme import Ui
from ccmem.vectors import open_store

FOLDER = "-home-x/memory"
OTHER = "-home-y/memory"
DAY = 24 * 3600

WRANGLER_OLD = """---
name: reference-wrangler-login
description: "wrangler login needs port 8976 free"
metadata:
  type: reference
  modified: 2026-11-04T22:01:00.000Z
---

wrangler login always redirects to localhost:8976. Free the port first.
"""
WRANGLER_NEW = """---
name: reference-wrangler-login-port
description: "wrangler login only works on callback port 8976"
metadata:
  type: reference
  modified: 2026-11-04T22:37:00.000Z
---

--callback-port does not work; Cloudflare's OAuth redirect is fixed to 8976. Find the holder
with ss -ltnp before logging in.
"""
WRANGLER_DEVCONTAINER = """---
name: devcontainer-wrangler-login
description: "wrangler login inside a devcontainer"
metadata:
  type: feedback
  modified: 2026-11-05T01:00:00.000Z
---

In a devcontainer run wrangler login --browser false --callback-host 127.0.0.1.
"""
WRANGLER_TOKEN = """---
name: wrangler-token-expiry
description: "wrangler OAuth token expires daily in the devcontainer"
metadata:
  type: reference
  modified: 2026-11-06T01:00:00.000Z
---

The wrangler token expires about daily; log in again with --browser false and the port 8976
callback.
"""
HEAT_A = """---
name: heat-pump-setpoint
description: "heat pump takes integer degrees only"
metadata:
  type: reference
---

The heat pump accepts whole degrees only.
"""
HEAT_B = """---
name: heat-pump-half-degrees
description: "heat pump takes half degrees"
metadata:
  type: reference
---

The heat pump accepts setpoints in half degrees.
"""
TICKET_A = """---
name: project-inv4001
description: "INV-4001 deploy order for site ABC"
metadata:
  type: project
---

INV-4001: deploy the gateway before the analyser at site ABC.
"""
TICKET_B = """---
name: project-inv4002
description: "INV-4002 deploy order for site XYZ"
metadata:
  type: project
---

INV-4002: deploy the analyser before the gateway at site XYZ.
"""
INDEX = """# Memory Index

## Reference
- [Wrangler login](reference_cli_login.md) - redirect fixed to 8976
- [Wrangler login port](reference_cli_login_port.md) - must be 8976 and free
- [Heat pump](heat_a.md) - integer degrees
## People
- [Someone](someone.md) - a person
"""

VECTORS = {
    "reference_cli_login.md": [1.0, 0.0, 0.0, 0.0],
    "reference_cli_login_port.md": [0.9, 0.44, 0.0, 0.0],
    "devcontainer_cli_login.md": [0.6, 0.8, 0.0, 0.0],
    "wrangler_token.md": [0.75, 0.66, 0.0, 0.0],
    "heat_a.md": [0.0, 0.0, 0.0, 1.0],
    "heat_b.md": [0.0, 0.0, 0.24, 0.97],
    "inv4001.md": [0.0, 0.0, 1.0, 0.0],
    "inv4002.md": [0.0, 0.0, 0.96, 0.28],
}
"""Head vectors (normalised on write): look-alikes are close and groups are far. The
devcontainer and token notes are close to the port note and to each other but not to the
oldest wrangler note, so they join its group only through two links each."""


class FakeHaiku:
    """Answers the check and merge prompts from the note file names on stdin."""

    def __init__(self) -> None:
        self.check_calls = 0
        self.merge_calls = 0
        self.inputs: list[str] = []
        self.hook_inputs: list[str] = []

    def __call__(self, system_prompt, stdin_text, schema, timeout=0):
        self.inputs.append(stdin_text)
        if schema is cards.CARD_SCHEMA:
            out = {"card": "a card", "check": "", "kind": "reference"}
        elif schema is dedupe.MERGE_SCHEMA:
            self.merge_calls += 1
            out = {"description": "wrangler login only works on port 8976, which must be free",
                   "body": "wrangler login redirects to localhost:8976; --callback-port does "
                           "not work. Free the port (ss -ltnp) before logging in."}
        elif schema is dedupe.HOOK_SCHEMA:
            self.hook_inputs.append(stdin_text)
            out = {"hook": "port 8976 only, free it first"}
        else:
            self.check_calls += 1
            out = {"relation": self.relation(stdin_text).value, "reason": "fake reason"}
        return {"structured_output": out, "usage": {"input_tokens": 100, "output_tokens": 20},
                "total_cost_usd": 0.001}

    @staticmethod
    def relation(stdin_text: str) -> Relation:
        if "heat_" in stdin_text:
            return (Relation.CONTRADICTION if "half degrees" in stdin_text
                    else Relation.DUPLICATE if "accepts whole degrees only" in stdin_text
                    and stdin_text.count("whole degrees") > 1 else Relation.DISTINCT)
        if "wrangler_other.md" in stdin_text:
            return Relation.CONTRADICTION
        if "inv400" in stdin_text:
            return Relation.DISTINCT
        if "devcontainer_cli_login.md" in stdin_text:
            return (Relation.OVERLAP if "reference_cli_login_port.md" in stdin_text
                    or "wrangler_token.md" in stdin_text else Relation.DISTINCT)
        return Relation.OVERLAP


@pytest.fixture
def haiku(monkeypatch) -> FakeHaiku:
    fake = FakeHaiku()
    monkeypatch.setattr(llm, "run_structured", fake)
    return fake


@pytest.fixture
def rebuilds() -> list[tuple[str, bool]]:
    return []


@pytest.fixture
def world(tmp_path):
    projects = tmp_path / "projects"
    (projects / FOLDER).mkdir(parents=True)
    (projects / OTHER).mkdir(parents=True)
    places = DedupePlaces(projects_root=projects, dedupe_dir=tmp_path / "data" / "dedupe",
                          vectors=tmp_path / "data" / "vectors.sqlite",
                          cache_dir=tmp_path / "data" / "cache", state_dir=tmp_path / "state")
    return places


def write_note(places: DedupePlaces, filename: str, text: str, age_days: float = 0.0,
               folder: str = FOLDER) -> Path:
    path = places.projects_root / folder / filename
    path.write_text(text)
    moment = time.time() - age_days * DAY
    os.utime(path, (moment, moment))
    return path


def write_vectors(places: DedupePlaces, folder_of: dict[str, str] | None = None) -> None:
    db = open_store(places.vectors)
    for filename, raw in VECTORS.items():
        folder = (folder_of or {}).get(filename, FOLDER)
        vector = np.asarray(raw, dtype=np.float32)
        vector /= np.linalg.norm(vector)
        doc_id = f"{folder}/{filename}"
        db.execute("INSERT OR REPLACE INTO unit VALUES (?,?,?,?,?)",
                   (f"{doc_id}#head", doc_id, "head", "x", vector.tobytes()))
    db.commit()
    db.close()


def stub_rebuild(calls: list[tuple[str, bool]]):
    return lambda reason, holding: calls.append((reason, holding))


def wrangler_pair(places: DedupePlaces, age_days: float = 0.0) -> tuple[Path, Path]:
    old = write_note(places, "reference_cli_login.md", WRANGLER_OLD, age_days + 0.02)
    new = write_note(places, "reference_cli_login_port.md", WRANGLER_NEW, age_days)
    (places.projects_root / FOLDER / "MEMORY.md").write_text(INDEX)
    write_vectors(places)
    return old, new


# --------------------------------------------------------------------- write time


def test_written_note_merges_into_the_older_note_and_the_newer_moves_to_the_archive(
        world, haiku, rebuilds):
    old, new = wrangler_pair(world)
    run = dedupe.check_written(world, holding_cards_lock=True,
                               rebuild=stub_rebuild(rebuilds))
    assert len(run.merges) == 1
    record = run.merges[0]
    assert record.survivor == f"{FOLDER}/reference_cli_login.md"
    assert not new.exists()
    merged = old.read_text()
    assert merged.startswith("---\nname: reference-wrangler-login\n")
    assert ('description: "wrangler login only works on port 8976, which must be free"'
            in merged)
    assert 'merged_from: ["reference_cli_login_port.md"]' in merged
    assert "  type: reference\n  modified: 2026-11-04T22:01:00.000Z" in merged
    assert merged.rstrip().endswith("Free the port (ss -ltnp) before logging in.")
    archived = world.archive / record.merge_id
    assert (archived / f"{FOLDER.replace('/', '__')}__reference_cli_login_port.md"
            ).read_text() == WRANGLER_NEW
    assert (archived / record.survivor_before).read_text() == WRANGLER_OLD
    logged = [json.loads(line) for line in world.merge_log.read_text().splitlines()]
    assert logged[0]["kind"] == "merge" and logged[0]["absorbed"][0]["path"] == str(new)
    assert "fake reason" in logged[0]["reasons"][0]
    assert rebuilds == [("notes merged by the memory check", True)]
    assert haiku.merge_calls == 1


def test_model_input_is_redacted(world, haiku, rebuilds, monkeypatch):
    seen = []
    monkeypatch.setattr(dedupe, "redact_text", lambda text: (seen.append(text) or
                                                             type("R", (), {"text": text})()))
    wrangler_pair(world)
    dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    assert any("Free the port first." in text for text in seen)


def test_merged_note_is_not_checked_again(world, haiku, rebuilds):
    wrangler_pair(world)
    dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    calls = haiku.check_calls + haiku.merge_calls
    again = dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    assert again.checked == [] and again.merges == []
    assert haiku.check_calls + haiku.merge_calls == calls
    assert len(rebuilds) == 1
    checked = json.loads(world.checked.read_text())
    survivor = world.projects_root / FOLDER / "reference_cli_login.md"
    assert checked[f"{FOLDER}/reference_cli_login.md"] == dedupe.text_hash(
        survivor.read_text())


def test_notes_not_written_recently_are_recorded_without_a_check(world, haiku, rebuilds):
    wrangler_pair(world, age_days=3)
    run = dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    assert run.checked == [] and haiku.check_calls == 0
    assert len(json.loads(world.checked.read_text())) == 2


def test_keyword_overlap_finds_neighbours_when_there_are_no_vectors(world, haiku, rebuilds):
    write_note(world, "a.md", "---\nname: a\ndescription: wrangler login port 8976\n---\n"
                              "wrangler login callback port 8976 localhost redirect oauth\n", 0.1)
    write_note(world, "b.md", "---\nname: b\ndescription: wrangler login port 8976 free\n---\n"
                              "wrangler login callback port 8976 localhost redirect\n")
    run = dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    assert run.pairs == 1 and run.verdicts[0].pair.closeness is None
    assert len(run.merges) == 1


# ------------------------------------------------------------------ contradictions


def heat_pair(places: DedupePlaces) -> tuple[Path, Path]:
    a = write_note(places, "heat_a.md", HEAT_A, 0.1)
    b = write_note(places, "heat_b.md", HEAT_B)
    (places.projects_root / FOLDER / "MEMORY.md").write_text(INDEX)
    write_vectors(places)
    return a, b


def test_contradiction_marks_both_notes_disputed_and_merges_nothing(world, haiku, rebuilds,
                                                                    private_usefulness):
    a, b = heat_pair(world)
    run = dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    assert run.merges == [] and len(run.contradictions) == 1
    assert a.read_text() == HEAT_A and b.read_text() == HEAT_B
    assert (world.projects_root / FOLDER / "MEMORY.md").read_text() == INDEX
    assert rebuilds == []
    records = usefulness.usefulness_of(private_usefulness, [f"{FOLDER}/heat_a.md",
                                                            f"{FOLDER}/heat_b.md"])
    line_a = records[f"{FOLDER}/heat_a.md"].dispute.line()
    assert line_a.startswith("Disputed: on ")
    assert "the memory check found it disagrees with heat_b.md: fake reason." in line_a
    assert "heat_a.md" in records[f"{FOLDER}/heat_b.md"].dispute.line()
    assert records[f"{FOLDER}/heat_a.md"].rate == usefulness.NEUTRAL.rate
    assert [c.notes for c in dedupe.open_contradictions(world)] == [
        (f"{FOLDER}/heat_a.md", f"{FOLDER}/heat_b.md")]
    assert dedupe.history(world.dedupe_dir).contradictions[0].reason == "fake reason"


def test_contradiction_resolves_when_the_changed_pair_agrees(world, haiku, rebuilds,
                                                              private_usefulness):
    heat_pair(world)
    dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    write_note(world, "heat_b.md", HEAT_B.replace("half degrees", "steps of one degree"))
    run = dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    assert len(run.resolved) == 1
    assert dedupe.open_contradictions(world) == []
    assert usefulness.usefulness_of(private_usefulness, [f"{FOLDER}/heat_a.md"]) == {}


# ---------------------------------------------------------------------- MEMORY.md


def test_absorbed_line_leaves_memory_md_and_the_survivor_line_takes_the_new_hook(
        world, haiku, rebuilds):
    wrangler_pair(world)
    dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    index = (world.projects_root / FOLDER / "MEMORY.md").read_text()
    assert index == INDEX.replace(
        "- [Wrangler login](reference_cli_login.md) - redirect fixed to 8976\n"
        "- [Wrangler login port](reference_cli_login_port.md) - must be 8976 and free\n",
        "- [Wrangler login](reference_cli_login.md) - port 8976 only, free it first\n")
    assert haiku.hook_inputs == [
        "Current hook: redirect fixed to 8976\n"
        "Hooks of the notes merged into it:\n- must be 8976 and free\n"
        "Merged note's description: wrangler login only works on port 8976, which must be free"]


def test_survivor_hook_is_kept_when_the_description_did_not_change(world, haiku, rebuilds):
    wrangler_pair(world)
    survivor = world.projects_root / FOLDER / "reference_cli_login.md"
    survivor.write_text(WRANGLER_OLD.replace(
        "wrangler login needs port 8976 free",
        "wrangler login only works on port 8976, which must be free"))
    dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    index = (world.projects_root / FOLDER / "MEMORY.md").read_text()
    assert "- [Wrangler login](reference_cli_login.md) - redirect fixed to 8976" in index
    assert "reference_cli_login_port.md" not in index


def test_survivor_hook_is_kept_when_it_would_take_memory_md_over_the_cap(
        world, haiku, rebuilds, monkeypatch):
    wrangler_pair(world)
    index_path = world.projects_root / FOLDER / "MEMORY.md"
    port_line = "- [Wrangler login port](reference_cli_login_port.md) - must be 8976 and free\n"
    monkeypatch.setattr(dedupe, "MEMORY_INDEX_CAP_BYTES", len(INDEX) - len(port_line))
    dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    index = index_path.read_text()
    assert "- [Wrangler login](reference_cli_login.md) - redirect fixed to 8976" in index
    assert "## People\n- [Someone](someone.md) - a person" in index
    assert "reference_cli_login_port.md" not in index


def test_notes_in_different_folders_never_merge(world, haiku, rebuilds):
    old = write_note(world, "reference_cli_login.md", WRANGLER_OLD, 0.1)
    new = write_note(world, "reference_cli_login_port.md", WRANGLER_NEW, folder=OTHER)
    index = world.projects_root / FOLDER / "MEMORY.md"
    index.write_text("# x\n- [W](reference_cli_login.md) - a\n")
    other_index = world.projects_root / OTHER / "MEMORY.md"
    other_index.write_text("# y\n- [P](reference_cli_login_port.md) - b\n")
    write_vectors(world, {"reference_cli_login_port.md": OTHER})
    run = dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    assert [v.relation for v in run.verdicts] == [Relation.OVERLAP]
    assert run.merges == [] and run.groups == []
    assert old.read_text() == WRANGLER_OLD and new.read_text() == WRANGLER_NEW
    assert index.read_text() == "# x\n- [W](reference_cli_login.md) - a\n"
    assert other_index.read_text() == "# y\n- [P](reference_cli_login_port.md) - b\n"
    assert rebuilds == []
    notes = dedupe.load_notes(world.projects_root)
    assert "different memory folders" in dedupe.render_plan(run, notes, applied=True)


def test_a_contradiction_across_folders_is_still_marked(world, haiku, rebuilds,
                                                       private_usefulness):
    write_note(world, "heat_a.md", HEAT_A, 0.1)
    write_note(world, "heat_b.md", HEAT_B, folder=OTHER)
    write_vectors(world, {"heat_b.md": OTHER})
    run = dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    assert run.merges == [] and len(run.contradictions) == 1
    assert [c.notes for c in dedupe.open_contradictions(world)] == [
        (f"{FOLDER}/heat_a.md", f"{OTHER}/heat_b.md")]


def write_unit_vectors(places: DedupePlaces, vectors: dict[str, list[float]]) -> None:
    db = open_store(places.vectors)
    for doc_id, raw in vectors.items():
        vector = np.asarray(raw, dtype=np.float32)
        vector /= np.linalg.norm(vector)
        db.execute("INSERT OR REPLACE INTO unit VALUES (?,?,?,?,?)",
                   (f"{doc_id}#head", doc_id, "head", "x", vector.tobytes()))
    db.commit()
    db.close()


def test_undo_cross_folder_restores_each_folders_notes_and_keeps_the_same_folder_merge(
        world, haiku, rebuilds, monkeypatch):
    old = write_note(world, "reference_cli_login.md", WRANGLER_OLD, 0.3)
    port = write_note(world, "reference_cli_login_port.md", WRANGLER_NEW, 0.2)
    token = write_note(world, "wrangler_token.md", WRANGLER_TOKEN, 0.1, folder=OTHER)
    index = world.projects_root / FOLDER / "MEMORY.md"
    index.write_text(INDEX)
    other_index_text = "# y\n- [Token](wrangler_token.md) - expires daily\n- [Q](q.md) - c\n"
    other_index = world.projects_root / OTHER / "MEMORY.md"
    other_index.write_text(other_index_text)
    write_unit_vectors(world, {f"{FOLDER}/reference_cli_login.md": [1.0, 0.0],
                               f"{FOLDER}/reference_cli_login_port.md": [1.0, 0.1],
                               f"{OTHER}/wrangler_token.md": [1.0, 0.15]})
    token_mtime = token.stat().st_mtime_ns
    with monkeypatch.context() as patched:
        patched.setattr(dedupe, "ruled_apart", lambda a, b: None)
        first = dedupe.apply_backlog(world, rebuild=stub_rebuild(rebuilds))
    assert sorted(first.merges[0].absorbed[n]["note_id"] for n in range(2)) == [
        f"{FOLDER}/reference_cli_login_port.md", f"{OTHER}/wrangler_token.md"]
    assert not token.exists() and "wrangler_token.md" not in other_index.read_text()
    db = open_store(world.vectors)
    db.execute("DELETE FROM unit WHERE doc_id != ?", (f"{FOLDER}/reference_cli_login.md",))
    db.commit()
    db.close()

    split = dedupe.undo_cross_folder(world, rebuild=stub_rebuild(rebuilds))
    assert split.undone == [first.merges[0].merge_id]
    assert token.read_text() == WRANGLER_TOKEN and token.stat().st_mtime_ns == token_mtime
    assert other_index.read_text() == other_index_text
    assert len(split.remerged) == 1
    again = split.remerged[0]
    assert again.survivor == f"{FOLDER}/reference_cli_login.md"
    assert [a["note_id"] for a in again.absorbed] == [
        f"{FOLDER}/reference_cli_login_port.md"]
    assert not port.exists()
    assert 'merged_from: ["reference_cli_login_port.md"]' in old.read_text()
    assert "reference_cli_login_port.md" not in index.read_text()
    assert "- [Heat pump](heat_a.md) - integer degrees" in index.read_text()
    assert rebuilds[-1] == ("merges across memory folders undone", False)
    history = dedupe.history(world.dedupe_dir)
    assert [m.undone for m in history.merges] == [False, True]
    assert dedupe.undo_cross_folder(world, rebuild=stub_rebuild(rebuilds)).undone == []


# ------------------------------------------------------------------------ backlog


def backlog_world(places: DedupePlaces) -> None:
    write_note(places, "reference_cli_login.md", WRANGLER_OLD, 30)
    write_note(places, "reference_cli_login_port.md", WRANGLER_NEW, 29)
    write_note(places, "devcontainer_cli_login.md", WRANGLER_DEVCONTAINER, 28)
    write_note(places, "wrangler_token.md", WRANGLER_TOKEN, 27)
    write_note(places, "heat_a.md", HEAT_A, 20)
    write_note(places, "heat_b.md", HEAT_B, 10)
    write_note(places, "inv4001.md", TICKET_A, 5)
    write_note(places, "inv4002.md", TICKET_B, 4)
    (places.projects_root / FOLDER / "MEMORY.md").write_text(INDEX)
    write_vectors(places)


def test_backlog_dry_run_groups_transitive_repeats_and_writes_nothing(world, haiku):
    backlog_world(world)
    before = {p.name: p.read_text() for p in (world.projects_root / FOLDER).iterdir()}
    run, notes = dedupe.plan_backlog(world)
    merging = [g for g in run.groups if not g.skipped]
    assert len(merging) == 1
    group = merging[0]
    assert group.survivor == f"{FOLDER}/reference_cli_login.md"
    assert group.absorbed == [f"{FOLDER}/reference_cli_login_port.md",
                              f"{FOLDER}/devcontainer_cli_login.md",
                              f"{FOLDER}/wrangler_token.md"]
    relations = {frozenset(Path(n).name for n in v.pair.key): v.relation for v in run.verdicts}
    assert relations[frozenset({"inv4001.md", "inv4002.md"})] is Relation.DISTINCT
    assert relations[frozenset({"heat_a.md", "heat_b.md"})] is Relation.CONTRADICTION
    assert frozenset({"reference_cli_login.md",
                      "devcontainer_cli_login.md"}) not in relations
    after = {p.name: p.read_text() for p in (world.projects_root / FOLDER).iterdir()}
    assert after == before and not world.merge_log.exists()
    report = dedupe.render_plan(run, notes, applied=False)
    assert "WOULD MERGE: 1 groups, 3 notes absorbed (8 -> 5 notes)" in report
    assert "CONTRADICTIONS: 1 pairs" in report and "DISTINCT: 1" in report


def test_group_with_a_contradiction_inside_is_left_alone(world, haiku):
    backlog_world(world)
    run, notes = dedupe.plan_backlog(world)
    pair = next(v.pair for v in run.verdicts if "heat_a" in v.pair.older)
    wrangler = next(v.pair for v in run.verdicts if v.relation is Relation.OVERLAP)
    verdicts = [dedupe.Verdict(wrangler, Relation.OVERLAP, "x"),
                dedupe.Verdict(dedupe.NearPair(wrangler.older, pair.older, 0.9, 0.1),
                               Relation.DUPLICATE, "x"),
                dedupe.Verdict(dedupe.NearPair(wrangler.newer, pair.older, 0.9, 0.1),
                               Relation.CONTRADICTION, "x")]
    groups = dedupe.merge_groups(verdicts, notes)
    assert groups[0].skipped == "two of its notes contradict each other"


def test_backlog_apply_merges_and_reuses_the_dry_runs_verdicts(world, haiku, rebuilds):
    backlog_world(world)
    dedupe.plan_backlog(world)
    judged = haiku.check_calls
    run = dedupe.apply_backlog(world, rebuild=stub_rebuild(rebuilds))
    assert haiku.check_calls == judged and run.usage.cached == judged
    assert len(run.merges) == 1 and len(run.merges[0].absorbed) == 3
    assert sorted(p.name for p in (world.projects_root / FOLDER).iterdir()) == [
        "MEMORY.md", "heat_a.md", "heat_b.md", "inv4001.md", "inv4002.md",
        "reference_cli_login.md"]
    assert len(run.contradictions) == 1
    assert rebuilds == [("notes merged by mem dedupe", False)]


# --------------------------------------------------------------------------- undo


def test_undo_restores_the_notes_their_times_and_memory_md(world, haiku, rebuilds):
    backlog_world(world)
    folder = world.projects_root / FOLDER
    before = {p.name: (p.read_text(), p.stat().st_mtime_ns) for p in folder.iterdir()
              if p.name != "MEMORY.md"}
    run = dedupe.apply_backlog(world, rebuild=stub_rebuild(rebuilds))
    merge_id = run.merges[0].merge_id
    dedupe.undo(merge_id, world, rebuild=stub_rebuild(rebuilds))
    after = {p.name: (p.read_text(), p.stat().st_mtime_ns) for p in folder.iterdir()
             if p.name != "MEMORY.md"}
    assert after == before
    assert (folder / "MEMORY.md").read_text() == INDEX
    assert rebuilds[-1] == (f"merge {merge_id} undone", False)
    assert dedupe.history(world.dedupe_dir).merges[0].undone
    with pytest.raises(dedupe.DedupeError, match="already undone"):
        dedupe.undo(merge_id, world, rebuild=stub_rebuild(rebuilds))


def test_undone_notes_are_kept_apart(world, haiku, rebuilds):
    backlog_world(world)
    run = dedupe.apply_backlog(world, rebuild=stub_rebuild(rebuilds))
    dedupe.undo(run.merges[0].merge_id, world, rebuild=stub_rebuild(rebuilds))
    again, _ = dedupe.plan_backlog(world)
    assert [g for g in again.groups if not g.skipped] == []


def test_undo_refuses_when_the_survivor_changed_unless_forced(world, haiku, rebuilds):
    wrangler_pair(world)
    run = dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    survivor = world.projects_root / FOLDER / "reference_cli_login.md"
    survivor.write_text(survivor.read_text() + "\nA later edit.\n")
    merge_id = run.merges[0].merge_id
    with pytest.raises(dedupe.DedupeError, match="changed since merge"):
        dedupe.undo(merge_id, world, rebuild=stub_rebuild(rebuilds))
    dedupe.undo(merge_id, world, force=True, rebuild=stub_rebuild(rebuilds))
    assert survivor.read_text() == WRANGLER_OLD
    assert "A later edit." in next(
        (world.archive / merge_id).glob("survivor-at-undo__*")).read_text()


def test_undo_all_puts_back_every_merge_newest_first(world, haiku, rebuilds):
    wrangler_pair(world)
    dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    write_note(world, "heat_a.md", HEAT_A, 0.1)
    write_note(world, "heat_b.md", HEAT_A.replace("heat-pump-setpoint", "heat-pump-copy"))
    second = dedupe.check_written(world, rebuild=stub_rebuild(rebuilds))
    assert len(second.merges) == 1
    undone = dedupe.undo_all(world, rebuild=stub_rebuild(rebuilds))
    assert undone == [second.merges[0].merge_id, dedupe.merge_records(world)[0][0]["merge_id"]]
    assert (world.projects_root / FOLDER / "MEMORY.md").read_text() == INDEX
    assert (world.projects_root / FOLDER / "reference_cli_login_port.md").read_text() \
        == WRANGLER_NEW


# ---------------------------------------------------------------------------- cli


def test_mem_dedupe_dry_run_list_and_undo(world, haiku, tmp_path, monkeypatch):
    backlog_world(world)
    locations = Locations(projects_root=world.projects_root, data_dir=tmp_path / "data",
                          state_dir=world.state_dir, vectors=world.vectors,
                          notes_index=tmp_path / "data" / "index.sqlite",
                          cards_dir=tmp_path / "data" / "cards",
                          card_cache=tmp_path / "data" / "cache" / "cards")
    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(commands, "rebuild_for", lambda _: stub_rebuild(calls))
    ui = Ui(plain=True, width=120)
    dry = commands.run(["dedupe"], locations=locations, ui=ui)
    assert "WOULD MERGE: 1 groups" in dry and not world.merge_log.exists()
    applied = commands.run(["dedupe", "--apply"], locations=locations, ui=ui)
    assert "MERGED: 1 groups" in applied
    listed = commands.run(["dedupe", "--list"], locations=locations, ui=ui)
    assert "1 merges (3 notes absorbed), 0 undone; 1 contradictions open" in listed
    merge_id = dedupe.merge_records(world)[0][0]["merge_id"]
    assert merge_id in listed
    assert "undone" in commands.run(["dedupe", "--undo", merge_id], locations=locations, ui=ui)
    assert calls == [("notes merged by mem dedupe", False), (f"merge {merge_id} undone", False)]


def test_merge_rebuild_drops_the_absorbed_note_from_the_index(world, haiku, tmp_path):
    from ccmem.lexical import LexicalIndex

    wrangler_pair(world)
    locations = Locations(projects_root=world.projects_root, data_dir=tmp_path / "data",
                          state_dir=world.state_dir, vectors=world.vectors,
                          notes_index=tmp_path / "data" / "index.sqlite",
                          cards_dir=tmp_path / "data" / "cards",
                          card_cache=tmp_path / "data" / "cache" / "cards",
                          episodes_dir=tmp_path / "episodes")
    dedupe.check_written(world, rebuild=commands.rebuild_for(locations))
    index = LexicalIndex.open_read_only(locations.notes_index)
    ids = [row[0] for row in index.db.execute("SELECT id FROM note")]
    assert ids == [f"{FOLDER}/reference_cli_login.md"]
    body = index.db.execute("SELECT description FROM note").fetchone()[0]
    assert body == "wrangler login only works on port 8976, which must be free"


def test_background_card_run_checks_written_notes(world, haiku, tmp_path, monkeypatch):
    from ccmem import hook, jobs

    started = []
    monkeypatch.setattr(jobs, "start", lambda job, unit, session_id: started.append(unit))
    hook.start_index_refresh(hook.IndexScope.NOTES, "memory note written")
    assert started == ["ccm-index"]
    assert jobs.request_file("ccm-index").read_text() == (
        '{"scope": "--notes", "reason": "memory note written"}\n')
    monkeypatch.setattr(jobs, "run_cli", lambda lock, *args: started.append(args) or 0)
    assert jobs.main(["ccm-index"]) == 0
    assert started[1:] == [("index", "--notes", "--reason", "memory note written"),
                           "ccm-cards"]
    assert jobs.main(["ccm-cards"]) == 0
    assert started[3] == ("cards", "--reason", "memory note written", "--check-notes")

    wrangler_pair(world)
    locations = Locations(projects_root=world.projects_root, data_dir=tmp_path / "data",
                          state_dir=world.state_dir, vectors=world.vectors,
                          notes_index=tmp_path / "data" / "index.sqlite",
                          cards_dir=tmp_path / "data" / "cards",
                          card_cache=tmp_path / "data" / "cache" / "cards",
                          episodes_dir=tmp_path / "episodes")
    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(commands, "rebuild_for", lambda _: stub_rebuild(calls))
    out = commands.run(["cards", "--reason", "memory note written", "--check-notes"],
                       locations=locations, ui=Ui(plain=True, width=120))
    assert out.endswith("memory check: 2 notes checked, 1 merges, 0 contradictions")
    assert calls == [("notes merged by the memory check", True)]


def plain_note(places: DedupePlaces, filename: str, kind: str, description: str,
               age_days: float) -> None:
    write_note(places, filename, f"---\nname: {filename[:-3]}\ndescription: \"{description}\"\n"
                                 f"metadata:\n  type: {kind}\n---\n\n{description}.\n", age_days)


def test_a_chain_of_overlaps_does_not_pull_in_a_note_linked_only_through_another(world):
    plain_note(world, "a.md", "reference", "socket inode goes stale", 30)
    plain_note(world, "b.md", "reference", "integration test quirks", 20)
    plain_note(world, "c.md", "reference", "devcontainer test env", 10)
    plain_note(world, "d.md", "reference", "devcontainer build env", 5)
    notes = dedupe.load_notes(world.projects_root)
    ids = {k: f"{FOLDER}/{k}.md" for k in "abcd"}

    def overlap(x: str, y: str) -> dedupe.Verdict:
        return dedupe.Verdict(dedupe.NearPair(ids[x], ids[y], 0.85, 0.1), Relation.OVERLAP, "")

    groups = dedupe.merge_groups([overlap("a", "b"), overlap("b", "c"), overlap("c", "d")],
                                 notes)
    assert sorted((g.survivor, tuple(g.absorbed)) for g in groups) == [
        (ids["a"], (ids["b"],)), (ids["c"], (ids["d"],))]


def test_a_note_judged_distinct_from_the_survivor_stays_out(world):
    for name, age in (("a", 30), ("b", 20), ("c", 10)):
        plain_note(world, f"{name}.md", "reference", f"note {name}", age)
    notes = dedupe.load_notes(world.projects_root)
    a, b, c = (f"{FOLDER}/{k}.md" for k in "abc")
    verdicts = [dedupe.Verdict(dedupe.NearPair(a, b, 0.9, 0.1), Relation.OVERLAP, ""),
                dedupe.Verdict(dedupe.NearPair(b, c, 0.9, 0.1), Relation.DUPLICATE, ""),
                dedupe.Verdict(dedupe.NearPair(a, c, 0.9, 0.1), Relation.DISTINCT, "")]
    groups = dedupe.merge_groups(verdicts, notes)
    assert [(g.survivor, g.absorbed) for g in groups] == [(a, [b])]


def test_status_notes_and_references_and_different_tickets_never_merge(world):
    plain_note(world, "project_inv1881_group_fact.md", "project", "INV-1881 group fact", 30)
    plain_note(world, "project_inv2928_group_count.md", "project", "event group counting", 20)
    plain_note(world, "reference_app_repo.md", "reference", "where the app repo lives", 10)
    plain_note(world, "project_release_gate.md", "project", "deploy gate for the app", 5)
    notes = dedupe.load_notes(world.projects_root)
    tickets = dedupe.NearPair(f"{FOLDER}/project_inv1881_group_fact.md",
                              f"{FOLDER}/project_inv2928_group_count.md", 0.9, 0.2)
    kinds = dedupe.NearPair(f"{FOLDER}/reference_app_repo.md",
                            f"{FOLDER}/project_release_gate.md", 0.9, 0.2)
    verdicts = [dedupe.Verdict(tickets, Relation.OVERLAP, ""),
                dedupe.Verdict(kinds, Relation.OVERLAP, "")]
    assert dedupe.merge_groups(verdicts, notes) == []
    run = dedupe.CheckRun(trigger="backlog", notes=4, verdicts=verdicts)
    report = dedupe.render_plan(run, notes, applied=False)
    assert "KEPT APART BY RULE: 2 pairs Haiku would merge" in report
    assert "different tickets (INV-1881, INV-2928)" in report
    assert "a project status note and a standing rule or reference" in report


def test_a_contradiction_of_an_absorbed_note_passes_to_its_survivor(world, haiku, rebuilds,
                                                                    private_usefulness):
    backlog_world(world)
    write_note(world, "wrangler_other.md", WRANGLER_TOKEN.replace(
        "wrangler-token-expiry", "wrangler-other").replace("2026-11-06", "2026-11-07"), 26)
    db = open_store(world.vectors)
    vector = np.asarray([0.5, 0.866, 0.0, 0.0], dtype=np.float32)
    db.execute("INSERT INTO unit VALUES (?,?,?,?,?)", (f"{FOLDER}/wrangler_other.md#head",
               f"{FOLDER}/wrangler_other.md", "head", "x", vector.tobytes()))
    db.commit()
    db.close()
    run = dedupe.apply_backlog(world, rebuild=stub_rebuild(rebuilds))
    survivor, other = f"{FOLDER}/reference_cli_login.md", f"{FOLDER}/wrangler_other.md"
    assert run.merges[0].survivor == survivor
    pairs = {frozenset(c.notes) for c in dedupe.open_contradictions(world)}
    assert frozenset((survivor, other)) in pairs
    assert not any(set(p) & {f"{FOLDER}/wrangler_token.md",
                             f"{FOLDER}/reference_cli_login_port.md"} for p in pairs)
    dispute = usefulness.usefulness_of(private_usefulness, [survivor])[survivor].dispute
    assert "disagrees with wrangler_other.md" in dispute.line()


def test_dispute_line_cuts_a_long_reason_at_a_word(world, private_usefulness):
    pair = dedupe.NearPair(f"{FOLDER}/a.md", f"{FOLDER}/b.md", 0.9, 0.1)
    long_reason = "they disagree on the format " + "of the branch name " * 20
    dedupe.mark_contradiction(dedupe.Verdict(pair, Relation.CONTRADICTION, long_reason), world)
    line = usefulness.usefulness_of(private_usefulness, [pair.older])[pair.older].dispute.line()
    assert line.endswith("of the branch [...].")
    assert len(line) < 260
    assert dedupe.open_contradictions(world)[0].reason == long_reason


def test_paste_time_closeness_matches_the_checks(world):
    from ccmem import near_copies

    db = open_store(world.vectors)
    rng = np.random.default_rng(7)
    ids = [f"{FOLDER}/n{k}.md" for k in range(3)]
    for doc_id in ids:
        for label in ("head", "card", "chunk0", "chunk1"):
            vector = rng.normal(size=8).astype(np.float32)
            vector /= np.linalg.norm(vector)
            db.execute("INSERT INTO unit VALUES (?,?,?,?,?)",
                       (f"{doc_id}#{label}", doc_id, label, "x", vector.tobytes()))
    db.commit()
    db.close()
    everything = dedupe.NoteVectors.load(world.vectors)
    some = near_copies.NoteVectors.load(world.vectors, ids)
    for a in ids:
        for b in ids:
            assert some.closeness(a, b) == pytest.approx(everything.closeness(a, b), abs=2e-4)


def test_a_job_takes_the_requests_that_came_in_while_it_ran(monkeypatch):
    from ccmem import jobs

    monkeypatch.setattr(jobs, "start", lambda job, unit, session_id: None)
    runs = []

    def run_cards(requests):
        runs.append([r["reason"] for r in requests])
        if len(runs) == 1:
            jobs.request(jobs.Job.CARDS, {"reason": "while running"})
        return 0

    monkeypatch.setitem(jobs.RUNS, jobs.Job.CARDS, run_cards)
    jobs.request(jobs.Job.CARDS, {"reason": "a"})
    jobs.request(jobs.Job.CARDS, {"reason": "b"})
    assert jobs.main(["ccm-cards"]) == 0
    assert runs == [["a", "b"], ["while running"]]


def test_a_unit_that_cannot_be_started_is_logged_and_raised(monkeypatch, tmp_path):
    from ccmem import activity, jobs
    from ccmem.activity import read_jsonl

    monkeypatch.setenv(jobs.RUNNER_ENV, jobs.Runner.SYSTEMD.value)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(jobs.JobStartError, match="ccm-summarise@s1.service"):
        jobs.request(jobs.Job.SUMMARISE, {"transcript": "t.jsonl"}, "s1")
    [failed] = [r for r in read_jsonl(activity.ACTIVITY_LOG)
                if r["activity"] == "job_start_failed"]
    assert failed["unit"] == "ccm-summarise@s1"
