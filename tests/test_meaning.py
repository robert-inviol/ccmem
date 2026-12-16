"""Meaning search: the vector store, the service's socket protocol, how meaning similarity
moves a unit's probability in hook.recall, and how the hook, `mem status` and `mem log` record a meaning search that did
not run. The service runs in this process with a fake embedding model (tests/fakemeaning);
notes, indexes, logs and the socket live under temp folders only."""

import json
import os
import socket
import stat
import time
from pathlib import Path

import pytest
from fakemeaning import FakeEmbedder, start_service
from test_hook import base, run_hook, session_state, shadow_lines, state_dir

from ccmem import hook, meaning
from ccmem.build import build_index, no_summaries
from ccmem.cards import Card, content_hash, write_card
from ccmem.cli import Locations
from ccmem.episodes_store import episode_document_id
from ccmem.lexical import LexicalIndex
from ccmem.meaning import MeaningHit, MeaningResult, item_key
from ccmem.notes import Note, load_corpus, memory_folders
from ccmem.sessionlog import MEANING_DOWN_MARK
from ccmem.types import Cue
from ccmem.ui.commands import run as run_command
from ccmem.ui.theme import Ui
from ccmem.vectors import VectorTable, build_vectors, index_units

SESSION_ID = "aaaaaaaa-1111-2222-3333-444444444444"
OTHER_SESSION = "bbbbbbbb-1111-2222-3333-444444444444"
INGEST = "-home-x/memory/project_ingest.md"
TICKET = "-home-x/memory/project_ticket.md"
HEAT = "-home-x/memory/project_heat.md"
SUMMARY = episode_document_id(OTHER_SESSION, 0, 0, 0)
ITEMS = ["- fact: The analyser reads the queue named analysis-in.",
         "- decision: Deploy the gateway before the analyser.",
         "- dead end: Restarting the pod did not help."]

NOTES = {
    "project_ingest.md": "---\nname: project-ingest\ndescription: deploy order for the "
                         "gateway change\nmetadata:\n  type: project\n---\nDeploy the gateway "
                         "first, then the analyser.\n",
    "project_ticket.md": "---\nname: project-ticket\ndescription: INV-5150 status\nmetadata:\n"
                         "  type: project\n---\nINV-5150 is waiting for review in PR #900.\n",
    "project_heat.md": "---\nname: project-heat\ndescription: heat pump temperature\n"
                       "metadata:\n  type: project\n---\nWhole degrees only.\n",
}


def summary_note(path: Path) -> Note:
    return Note(id=SUMMARY, folder="episodes", path=path, name="Gateway rollout",
                description="Ship the gateway change", kind="episode",
                as_of="2026-11-20T01:00:00Z",
                body="Outcome: shipped.\n\n" + "\n".join(ITEMS), links=())


def write_notes(projects: Path, notes: dict[str, str] = NOTES) -> None:
    folder = projects / "-home-x" / "memory"
    folder.mkdir(parents=True, exist_ok=True)
    for filename, text in notes.items():
        (folder / filename).write_text(text)
    (folder / "MEMORY.md").write_text("# index\n")


def build(projects: Path, out: Path, with_summary: bool = True) -> Path:
    notes, failures = load_corpus(projects, memory_folders(projects))
    assert not failures
    extra = [summary_note(projects / "summary.json")] if with_summary else []
    build_index(notes + extra, out, [], summariser=no_summaries)
    return out


@pytest.fixture
def projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    projects = tmp_path / "projects"
    write_notes(projects)
    monkeypatch.setattr(hook, "PROJECTS_ROOT", projects)
    return projects


@pytest.fixture
def index(projects: Path, tmp_path: Path) -> Path:
    return build(projects, tmp_path / "shadow-index.sqlite")


@pytest.fixture
def sock() -> Path:
    return Path(os.environ[meaning.SOCKET_ENV])


@pytest.fixture
def service(sock: Path, index: Path, projects: Path, tmp_path: Path):
    running = start_service(sock, index, tmp_path / "vectors.sqlite", tmp_path / "cards",
                            projects, tmp_path / "activity.jsonl")
    yield running
    running.close()


def recall(index: Path, cue: Cue, outcome: hook.MeaningOutcome | None,
           shown: frozenset[str] = frozenset()) -> hook.Recall:
    lexical = LexicalIndex.open_read_only(index)
    try:
        return hook.recall(lexical, cue, shown, SESSION_ID, True, outcome)
    finally:
        lexical.db.close()


def outcome(*hits: tuple[str, float], items: dict[str, float] | None = None
            ) -> hook.MeaningOutcome:
    return hook.MeaningOutcome(hook.MeaningState.OK, MeaningResult(
        hits=[MeaningHit(doc_id=d, similarity=s, unit="head",
                         item_similarity=items if d == SUMMARY and items else {})
              for d, s in hits], ms=1.0))


# --------------------------------------------------------------------------- vectors


def test_units_cover_cards_chunks_and_summary_items(index, projects, tmp_path):
    cards = tmp_path / "cards"
    write_card(cards, Card(note_id=INGEST, content_hash=content_hash(NOTES["project_ingest.md"]),
                           card="Gateway goes out before the analyser.", check="", kind="state",
                           written="x"))
    write_card(cards, Card(note_id=HEAT, content_hash="old", card="stale card", check="",
                           kind="state", written="x"))
    units = {u.unit_id: u for u in index_units(index, cards, projects)}
    assert f"{INGEST}#card" in units and f"{HEAT}#card" not in units
    assert units[f"{INGEST}#card"].text.startswith("project-ingest. deploy order for the")
    assert f"{INGEST}#head" in units and f"{INGEST}#chunk0" in units
    assert units[f"{SUMMARY}#chunk0"].text.startswith("Gateway rollout. Ship the gateway change\n")
    item_units = [u for u in units.values() if u.doc_id == SUMMARY and u.label.startswith("item:")]
    assert sorted(u.label for u in item_units) == sorted(f"item:{item_key(i)}" for i in ITEMS)
    assert any(u.text == "Gateway rollout: decision: Deploy the gateway before the analyser."
               for u in item_units)


def test_vector_build_embeds_only_new_or_changed_units(index, projects, tmp_path):
    store, cards = tmp_path / "vectors.sqlite", tmp_path / "cards"
    embedder = FakeEmbedder()
    first = build_vectors(index_units(index, cards, projects), store, embedder.name,
                          embedder.embed_passages, batch=2)
    assert first.embedded == first.units and first.kept == first.removed == 0
    again = build_vectors(index_units(index, cards, projects), store, embedder.name,
                          embedder.embed_passages)
    assert again.embedded == 0 and again.kept == first.units
    (projects / "-home-x" / "memory" / "project_heat.md").unlink()
    changed = dict(NOTES)
    del changed["project_heat.md"]
    changed["project_ticket.md"] = changed["project_ticket.md"].replace("review", "merge")
    write_notes(projects, changed)
    build(projects, index)
    third = build_vectors(index_units(index, cards, projects), store, embedder.name,
                          embedder.embed_passages)
    assert third.embedded == 1 and third.removed == 2
    assert embedder.passages[-1].endswith("INV-5150 is waiting for merge in PR #900.")
    other_model = build_vectors(index_units(index, cards, projects), store, "other",
                                embedder.embed_passages)
    assert other_model.embedded == other_model.units


def test_summary_items_rank_items_but_not_their_document():
    import numpy as np

    table = VectorTable(doc_ids=[SUMMARY, SUMMARY, INGEST],
                        labels=["head", "item:abc", "chunk0"],
                        matrix=np.array([[0.0, 1.0], [1.0, 0.0], [0.8, 0.6]], dtype=np.float32))
    ingest, summary = table.search(np.array([1.0, 0.0], dtype=np.float32), k=5)
    assert (ingest.doc_id, ingest.similarity, ingest.unit) == (INGEST, 0.8, "chunk0")
    assert (summary.doc_id, summary.similarity, summary.unit) == (SUMMARY, 0.0, "head")
    assert summary.item_similarity == {"abc": 1.0}
    assert table.search(np.array([1.0, 0.0], dtype=np.float32), k=5, hidden={INGEST}) == [summary]


# --------------------------------------------------------------------------- protocol


def test_socket_protocol_answers_one_json_line_per_request(service, sock):
    assert stat.S_IMODE(sock.stat().st_mode) == 0o600
    ping = meaning.request({"op": "ping"}, timeout=2.0)
    assert ping["model"] == "fake-concepts" and ping["documents"] == 4
    assert ping["vectors"] > ping["documents"]
    found = meaning.search("what is the rollout sequence?", timeout=2.0)
    assert found.hits[0].doc_id == INGEST and found.hits[0].similarity == 1.0
    summary = next(h for h in found.hits if h.doc_id == SUMMARY)
    assert summary.item_similarity[item_key(ITEMS[1])] == pytest.approx(0.7071, abs=1e-3)
    assert set(summary.item_similarity) == {item_key(item) for item in ITEMS}
    for payload, error in ((b"not json\n", "JSONDecodeError"),
                           (b'{"op": "dance"}\n', "unknown op"),
                           (b'{"op": "search", "text": " "}\n', "non-empty text")):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.connect(str(sock))
            conn.sendall(payload)
            reply = json.loads(conn.makefile().readline())
        assert reply["ok"] is False and error in reply["error"]
    with pytest.raises(meaning.MeaningDown, match="unknown op"):
        meaning.request({"op": "dance"}, timeout=2.0)


def test_client_reports_a_missing_or_silent_service(sock, tmp_path):
    with pytest.raises(meaning.MeaningDown, match="not running"):
        meaning.search("anything", timeout=0.1)
    silent = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    silent.bind(str(sock))
    silent.listen(1)
    try:
        started = time.monotonic()
        with pytest.raises(meaning.MeaningDown, match="no answer within 100 ms"):
            meaning.search("anything", timeout=0.1)
        assert time.monotonic() - started < 1.0
    finally:
        silent.close()


def test_service_reloads_vectors_when_the_index_changes(sock, index, projects, tmp_path):
    running = start_service(sock, index, tmp_path / "vectors.sqlite", tmp_path / "cards",
                            projects, tmp_path / "activity.jsonl", watch_seconds=0.05)
    try:
        assert meaning.request({"op": "ping"}, timeout=2.0)["documents"] == 4
        write_notes(projects, {"project_rain.md": "---\nname: project-rain\ndescription: "
                               "weather forecast scraper\nmetadata:\n  type: project\n---\n"
                               "Polls every hour.\n"})
        build(projects, index)
        deadline = time.monotonic() + 10
        while meaning.request({"op": "ping"}, timeout=2.0)["documents"] != 5:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        top = meaning.search("will it rain tomorrow", timeout=2.0).hits[0]
        assert top.doc_id == "-home-x/memory/project_rain.md"
        reply = meaning.request({"op": "refresh", "reason": "test"}, timeout=5.0)
        assert reply["changed"] is False
    finally:
        running.close()
    log = [json.loads(line) for line in (tmp_path / "activity.jsonl").read_text().splitlines()]
    built = [r for r in log if r["activity"] == "vectors_built"]
    assert built[0]["reason"] == "test start"
    assert built[-1]["reason"] == "index or cards changed" and built[-1]["embedded"] == 2


# --------------------------------------------------------------------------- fusion, gate


def test_meaning_alone_pastes_a_close_unit_and_not_a_far_one(index):
    cue = Cue(prompt="what is the release sequence?")
    assert recall(index, cue, None).candidates == []
    close = recall(index, cue, outcome((INGEST, 0.81)))
    assert [c.doc_id for c in close.pasted] == [INGEST]
    assert close.candidates[0].similarity == 0.81
    far = recall(index, cue, outcome((INGEST, 0.72)))
    assert far.pasted == [] and far.candidates[0].skipped is hook.SkipReason.TOO_WEAK
    assert not far.candidates[0].passes_gate


def test_a_ticket_match_does_not_paste_a_note_far_in_meaning(index):
    cue = Cue(prompt="where is INV-5150 at?")
    found = recall(index, cue, outcome((HEAT, 0.95), (INGEST, 0.9), (TICKET, 0.3)))
    assert [c.doc_id for c in found.pasted] == [HEAT, INGEST]
    ticket = next(c for c in found.candidates if c.doc_id == TICKET)
    assert ticket.hit.strong_tier and ticket.similarity == 0.3
    assert ticket.skipped is hook.SkipReason.TOO_WEAK
    down = recall(index, cue, hook.MeaningOutcome(hook.MeaningState.DOWN, error="down"))
    assert [c.doc_id for c in down.pasted] == [TICKET]


def test_without_meaning_the_ranking_is_the_keyword_and_name_search(index):
    cue = Cue(prompt="gateway analyser deploy", tool_events=["Bash: gh pr view INV-5150"])
    down = hook.MeaningOutcome(hook.MeaningState.DOWN, error="service not running")
    plain = recall(index, cue, None)
    assert [c.hit for c in recall(index, cue, down).candidates] == [c.hit for c in plain.candidates]
    assert all(c.similarity is None for c in plain.candidates)


def test_tool_events_count_at_lower_weight_than_the_prompt(index):
    prompt_hits = recall(index, Cue(prompt="heat pump temperature"), outcome())
    with_tools = recall(index, Cue(prompt="heat pump temperature",
                                   tool_events=["Read: /src/gateway/analyser/deploy.md"]),
                        outcome())
    assert prompt_hits.candidates[0].hit.note_id == HEAT
    assert with_tools.candidates[0].hit.note_id == HEAT


def test_summary_items_are_filtered_one_by_one(index):
    items = {item_key(ITEMS[0]): 0.2, item_key(ITEMS[1]): 0.9, item_key(ITEMS[2]): 0.5}
    found = recall(index, Cue(prompt="restart"), outcome((SUMMARY, 0.8), items=items))
    text = found.additional_context()
    assert text is not None
    lines = [line for line in text.splitlines() if line.startswith("- ")]
    assert lines == [ITEMS[1]]
    [summary] = found.pasted
    assert sorted(summary.decisions.values(), key=str) == [
        None, hook.SkipReason.TOO_WEAK, hook.SkipReason.TOO_WEAK]
    assert "Goal:" not in text


def test_meaning_outcome_uses_the_cached_result_for_the_same_prompt(service):
    cache: dict = {}
    first = hook.meaning_outcome("rollout sequence", cache, timeout=2.0)
    assert first.state is hook.MeaningState.OK and not first.result.cached
    again = hook.meaning_outcome("rollout sequence", cache, timeout=2.0)
    assert again.result.cached and again.similarities() == first.similarities()
    assert hook.meaning_outcome("", cache).state is hook.MeaningState.NO_PROMPT


# --------------------------------------------------------------------------- hook runs


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    write_notes(home / ".claude" / "projects")
    return home


@pytest.fixture
def home_index(home: Path, tmp_path: Path) -> Path:
    return build(home / ".claude" / "projects", tmp_path / "home-index.sqlite",
                 with_summary=False)


def status_locations(home: Path, index: Path, tmp_path: Path) -> Locations:
    state = state_dir(home)
    return Locations(notes_index=index, projects_root=home / ".claude" / "projects",
                     state_dir=state, shadow_log=state / "shadow.jsonl",
                     claude_home=home / ".claude", episodes_dir=tmp_path / "episodes",
                     sessions_index=tmp_path / "sessions.sqlite",
                     cards_dir=tmp_path / "cards", card_cache=tmp_path / "card-cache",
                     data_dir=tmp_path / "data", share_dir=tmp_path / "share",
                     vectors=tmp_path / "vectors.sqlite")


def run(argv: list[str], locations: Locations) -> str:
    return run_command(argv, locations, Ui(plain=True, width=120))


def test_hook_pastes_by_meaning_and_logs_the_similarity(home, home_index, sock, tmp_path):
    running = start_service(sock, home_index, tmp_path / "vectors.sqlite", tmp_path / "cards",
                            home / ".claude" / "projects", tmp_path / "activity.jsonl")
    try:
        result = run_hook(home, home_index, base("UserPromptSubmit",
                                                 prompt="what is the rollout sequence?"),
                          inject="1")
        assert result.returncode == 0, result.stderr
        context = json.loads(result.stdout)["hookSpecificOutput"]["additionalContext"]
        assert context.startswith("[memory recall: project_ingest.md")
        tool = run_hook(home, home_index, base("PostToolUse", tool_name="Bash",
                                               tool_input={"command": "ls"}), inject="1")
        assert tool.returncode == 0, tool.stderr
    finally:
        running.close()
    prompt_record, tool_record = shadow_lines(home)
    assert prompt_record["meaning"]["status"] == "ok" and "cached" not in prompt_record["meaning"]
    assert prompt_record["hits"][0]["note_id"] == INGEST
    assert prompt_record["hits"][0]["similarity"] == 1.0
    assert prompt_record["injected"] == [INGEST]
    assert tool_record["meaning"] == {"status": "ok", "ms": 0.0, "cached": True}
    assert session_state(home)["meaning_cache"]["hits"][0]["doc"] == INGEST


def test_hook_records_every_search_without_meaning_loudly(home, home_index, tmp_path):
    for prompt in ("zzzq", "what is the rollout sequence?", "where is INV-5150 at?"):
        result = run_hook(home, home_index, base("UserPromptSubmit", prompt=prompt), inject="1")
        assert result.returncode == 0, result.stderr
    records = shadow_lines(home)
    assert len(records) == 3
    assert all(r["meaning"]["status"] == "down" and "not running" in r["meaning"]["error"]
               for r in records)
    assert records[0]["hits"] == [] and records[1]["hits"] == []
    assert records[2]["injected"] == [TICKET] and "similarity" not in records[2]["hits"][0]
    locations = status_locations(home, home_index, tmp_path)
    status = run(["status"], locations)
    assert "Meaning search is down: service not running" in status
    assert "3 searches in the last 24 hours ran on keywords and names only, since " in status
    history = run(["session", SESSION_ID[:8], "--searches"], locations)
    assert history.count(MEANING_DOWN_MARK) == 3
    assert "best: nothing (no keyword or name match)" in history


def test_status_shows_a_running_service_and_its_timings(home, home_index, sock, tmp_path):
    running = start_service(sock, home_index, tmp_path / "vectors.sqlite", tmp_path / "cards",
                            home / ".claude" / "projects", tmp_path / "activity.jsonl")
    try:
        run_hook(home, home_index, base("UserPromptSubmit", prompt="rollout sequence please"),
                 inject="1")
        status = run(["status"], status_locations(home, home_index, tmp_path))
    finally:
        running.close()
    assert "down" not in status
    assert "Meaning search running on CPU (cpu)" in status
    assert "fake-concepts" in status and "pid " in status
    assert "from 3 notes and summaries" in status
    assert "1 searches used it, 0 ran without it" in status
    history = run(["session", SESSION_ID[:8]], status_locations(home, home_index, tmp_path))
    assert "(no card yet: pasted its description) (meaning 1.00)" in history
