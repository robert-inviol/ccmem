"""Strong entities (tickets, PRs, identifiers, site codes, specific hosts) rank a note
ahead of the fused list; weak entities (paths, repos, files, people) only break ties."""

from pathlib import Path

import pytest

from ccmem.build import build_index, no_summaries
from ccmem.entities import Entity, EntityExtractor, EntityKind
from ccmem.lexical import STRONG_ENTITY_SCORE, WEAK_ENTITY_BONUS, LexicalIndex, lexical_search
from ccmem.notes import load_corpus
from ccmem.types import Cue, Representation


def note(name: str, description: str, body: str) -> str:
    return f"---\nname: {name}\ndescription: {description}\nmetadata:\n  type: project\n---\n{body}\n"


NOTES = {
    "project_contract_skew.md": note(
        "project-contract-skew", "deploy order for AnalysisEntry changes",
        "Deploy the gateway before vlm-analyser when AnalysisEntry changes. See INV-5555."),
    "project_hive_stocktake.md": note(
        "project-hive-stocktake", "stock-take of the hive repo",
        "alice keeps the code in ~/src/acme-hive and ~/src/acme-hive/projects/x."),
    "project_hive_cutover.md": note(
        "project-hive-cutover", "cutover notes",
        "Run from /home/vscode/src/acme-hive/projects/acme-events-ingestion as alice."),
    "project_sidecar.md": note(
        "project-sidecar", "ccmem",
        "Clone of ~/src/acme-hive for reference; alice owns it."),
    "project_inv4444_rollout.md": note(
        "project-inv4444-rollout", "INV-4444 rollout state", "Rolled out to dev."),
    "project_unrelated_mentions.md": note(
        "project-unrelated-mentions", "camera calibration queue",
        "Calibration follows the INV-4444 rollout pattern."),
}
SHARED_TICKET_NOTES = {
    f"project_shared_{n}.md": note(f"project-shared-{n}", f"shared ticket note {n}",
                                   f"Part {n} of the INV-7777 rollout.")
    for n in range(8)
}


@pytest.fixture
def lexical(tmp_path: Path) -> LexicalIndex:
    folder = tmp_path / "projects" / "-home-x" / "memory"
    folder.mkdir(parents=True)
    for filename, text in {**NOTES, **SHARED_TICKET_NOTES}.items():
        (folder / filename).write_text(text)
    notes, failures = load_corpus(tmp_path / "projects", ["-home-x/memory"])
    assert not failures
    out = tmp_path / "index.sqlite"
    build_index(notes, out, [], summariser=no_summaries)
    return LexicalIndex.open_read_only(out)


def top(lexical: LexicalIndex, cue: Cue, k: int = 3):
    return lexical_search(lexical, cue, Representation.R1_BODY, k)


def test_entity_strength():
    found = EntityExtractor().extract(
        "INV-12 #711 class AnalysisEntry at updates.acme.com github.com ~/src/acme-hive "
        "alice schema.py /dev/null")
    strength = {(e.kind, e.value): e.strong for e in found}
    assert strength[(EntityKind.TICKET, "INV-12")]
    assert not strength[(EntityKind.PR, "#711")]
    assert strength[(EntityKind.IDENT, "AnalysisEntry")]
    assert strength[(EntityKind.HOST, "updates.acme.com")]
    assert not strength[(EntityKind.HOST, "github.com")]
    assert not strength[(EntityKind.PATH, "~/src/acme-hive")]
    assert not strength[(EntityKind.PERSON, "alice")]
    assert not strength[(EntityKind.FILE, "schema.py")]
    assert Entity(EntityKind.PATH, "/dev/null") not in found


def test_path_only_note_loses_to_ticket_note(lexical: LexicalIndex):
    cue = Cue(prompt="what is the status of INV-5555?", tool_events=[
        "Bash: cd /home/vscode/src/acme-hive/projects/acme-events-ingestion && git log -1",
        "Bash: git -C /home/vscode/src/acme-hive status",
    ])
    hits = top(lexical, cue)
    assert hits[0].note_id.endswith("project_contract_skew.md")
    assert hits[0].strong_tier and hits[0].score >= 1.0
    assert "ticket:INV-5555" in hits[0].entity_hits
    for hit in hits[1:]:
        assert not hit.strong_tier and hit.score < 1.0


def test_weak_entities_never_reach_the_strong_tier(lexical: LexicalIndex):
    cue = Cue(prompt="ok", tool_events=[
        "Bash: cd /home/vscode/src/acme-hive/projects/acme-events-ingestion && ls",
        "Read: /home/vscode/src/acme-hive/projects/x/README.md",
    ])
    hits = top(lexical, cue)
    assert hits and all(not hit.strong_tier and hit.score < 1.0 for hit in hits)
    assert any(e.startswith("path:") for e in hits[0].entity_hits)


def test_weak_bonus_adds_at_most_the_cap(lexical: LexicalIndex, monkeypatch):
    import ccmem.lexical as lexical_module

    cue = Cue(prompt="gateway before vlm-analyser", tool_events=[
        "Bash: cd /home/vscode/src/acme-hive/projects/acme-events-ingestion && ls"])
    with_bonus = {h.note_id: h.score for h in top(lexical, cue, k=20)}
    monkeypatch.setattr(lexical_module, "WEAK_ENTITY_BONUS", 0.0)
    without = {h.note_id: h.score for h in top(lexical, cue, k=20)}
    differences = [with_bonus[n] - without.get(n, 0.0) for n in with_bonus]
    assert max(differences) > 0
    assert all(0 <= d <= WEAK_ENTITY_BONUS + 1e-12 for d in differences)


def test_identifier_is_a_strong_entity(lexical: LexicalIndex):
    hits = top(lexical, Cue(prompt="", tool_events=['Bash: grep -rn "class AnalysisEntry" .']))
    assert hits[0].note_id.endswith("project_contract_skew.md")
    assert hits[0].strong_tier and "ident:AnalysisEntry" in hits[0].entity_hits


def test_entity_in_many_notes_stays_out_of_the_strong_tier(lexical: LexicalIndex):
    hits = top(lexical, Cue(prompt="where is the INV-7777 rollout"), k=10)
    shared = [h for h in hits if "ticket:INV-7777" in h.entity_hits]
    assert len(shared) == len(SHARED_TICKET_NOTES)
    assert not any(h.strong_tier for h in shared)
    assert STRONG_ENTITY_SCORE > 0


def test_repo_qualified_pr_is_strong_and_bare_pr_is_weak():
    found = EntityExtractor().extract(
        "see #47; gh pr view 51 -R acme-co/acme_auth_api --json title")
    strength = {(e.kind, e.value): e.strong for e in found}
    assert not strength[(EntityKind.PR, "#47")]
    assert strength[(EntityKind.PR, "acme-auth-api#51")]


def test_tool_name_is_not_a_cue_entity(lexical: LexicalIndex):
    from ccmem.lexical import cue_text

    text = cue_text(Cue(prompt="", tool_events=['AskUserQuestion: {"questions":[]}']))
    assert "AskUserQuestion" not in text
    assert "Bash" not in cue_text(Cue(prompt="", tool_events=["Bash: ls"]))


@pytest.mark.parametrize("ident", ["ModuleNotFoundError", "MemoryMax", "SendMessage"])
def test_generic_identifiers_are_not_entities(ident: str):
    assert not any(e.kind == EntityKind.IDENT for e in EntityExtractor().extract(ident))


def test_ticket_named_in_passing_ranks_below_the_note_about_it(lexical: LexicalIndex):
    hits = {h.note_id.rsplit("/", 1)[-1]: h for h in top(lexical, Cue(prompt="INV-4444?"), k=5)}
    assert hits["project_inv4444_rollout.md"].strong_tier
    assert not hits["project_unrelated_mentions.md"].strong_tier
