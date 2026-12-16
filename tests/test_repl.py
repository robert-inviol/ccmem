"""hook.recall, the search, gate and text building the hook and plain `mem` share, and the
interactive recall prompt built on it. Notes live under tmp_path only."""

from pathlib import Path

import pytest
from test_hook import GH, NOTES

from ccmem import hook
from ccmem.build import build_index, no_summaries
from ccmem.lexical import LexicalIndex
from ccmem.notes import load_corpus, memory_folders
from ccmem.repl import RecallRepl, Tried
from ccmem.types import Cue
from ccmem.ui.theme import Ui
from ccmem.ui.tryout import TryResult, render_try, try_result

CD_NOTE = "-home-x/memory/project_cd.md"


@pytest.fixture
def projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    projects = tmp_path / "projects"
    for folder, notes in NOTES.items():
        (projects / folder).mkdir(parents=True)
        for filename, text in notes.items():
            (projects / folder / filename).write_text(text)
    monkeypatch.setattr(hook, "PROJECTS_ROOT", projects)
    return projects


@pytest.fixture
def index_path(projects: Path, tmp_path: Path) -> Path:
    notes, failures = load_corpus(projects, memory_folders(projects))
    assert not failures
    out = tmp_path / "shadow-index.sqlite"
    build_index(notes, out, [], summariser=no_summaries)
    return out


def recall(index_path: Path, cue: Cue, shown: set[str] = frozenset(),
           session_id: str = "s", inject: bool = True) -> hook.Recall:
    index = LexicalIndex.open_read_only(index_path)
    try:
        return hook.recall(index, cue, shown, session_id, inject)
    finally:
        index.db.close()


def test_recall_pastes_a_strong_match_with_the_hook_text(index_path):
    found = recall(index_path, Cue(prompt="where is INV-2427 at?"))
    assert [c.hit.note_id for c in found.pasted] == [CD_NOTE]
    context = found.additional_context()
    assert context is not None and context.startswith("[memory recall: project_cd.md, written 20")
    assert "(no card yet) INV-2427" in context
    assert context.endswith(f"[full note: {index_path.parent / 'projects' / CD_NOTE}]")
    first = found.candidates[0]
    assert first.passes_gate and first.skipped is None


def test_recall_explains_every_hit_it_skips(index_path):
    cue = Cue(prompt="where is INV-2427 at?")
    shown = recall(index_path, cue, shown={CD_NOTE})
    assert shown.additional_context() is None
    assert shown.candidates[0].skipped is hook.SkipReason.ALREADY_SHOWN
    off = recall(index_path, cue, inject=False)
    assert off.additional_context() is None
    assert {c.skipped for c in off.candidates} == {hook.SkipReason.PASTING_OFF}
    weak = [c for c in recall(index_path, cue).candidates if not c.passes_gate]
    assert weak and all(c.skipped is hook.SkipReason.TOO_WEAK for c in weak)


def test_recall_has_no_fixed_note_count(index_path):
    found = recall(index_path, Cue(prompt="", tool_events=[
        "Bash: gh issue view INV-2427 INV-3001 INV-4004"]))
    assert len(found.pasted) == 3


def test_recall_skips_a_vanished_note(index_path, projects):
    (projects / CD_NOTE).unlink()
    found = recall(index_path, Cue(prompt="where is INV-2427 at?"))
    gone = next(c for c in found.candidates if c.doc_id == CD_NOTE)
    assert gone.skipped is hook.SkipReason.NOTE_GONE
    assert found.additional_context() is None


def tried(reply) -> TryResult:
    assert isinstance(reply, Tried)
    return try_result(reply)


def shown(reply) -> str:
    """The plain text `mem try` prints for a search."""
    return Ui(plain=True, width=140).render(render_try(tried(reply), Ui(plain=True, width=140),
                                                       details=True))


def test_repl_pastes_each_note_once_until_reset(index_path):
    repl = RecallRepl(index_path)
    first = tried(repl.handle("where is INV-2427 at?"))
    assert first.meaning.startswith("down (service not running")
    assert [(c.title, c.why) for c in first.candidates if c.pasted] == [
        ("project_cd.md", "pasted")]
    assert first.candidates[0].relevance == pytest.approx(0.76, abs=0.01)
    assert first.candidates[0].reasons[0] == "a ticket, PR or name in the prompt matches (+5.0)"
    assert first.pasted_text.startswith("[memory recall: project_cd.md, written 20")
    again = tried(repl.handle("where is INV-2427 at?"))
    assert again.pasted_text is None
    assert again.candidates[0].why == "already shown"
    assert "already shown" in shown(repl.handle("where is INV-2427 at?"))
    assert repl.handle("/reset").startswith("started over")
    assert tried(repl.handle("where is INV-2427 at?")).pasted_text is not None


def test_repl_tool_calls_join_the_cue_and_reads_count_as_shown(index_path, projects):
    repl = RecallRepl(index_path)
    repl.handle("what next?")
    out = tried(repl.handle("/tool gh issue view INV-3001"))
    assert out.pasted_text.startswith("[memory recall: project_heat_pump.md")
    assert out.tool_calls == ["Bash: gh issue view INV-3001"]
    assert repl.handle("/cue") == "prompt: what next?\ntool:   Bash: gh issue view INV-3001"
    fresh = RecallRepl(index_path)
    fresh.handle(f"/tool {projects / CD_NOTE}")
    assert tried(fresh.handle("where is INV-2427 at?")).candidates[0].why == "already shown"


def test_repl_redacts_drops_harness_text_and_knows_its_commands(index_path):
    repl = RecallRepl(index_path)
    repl.handle(f"INV-2427 token {GH}")
    assert GH not in repl.state.prompt and "[REDACTED:" in repl.state.prompt
    assert "harness text only" in repl.handle("<system-reminder>x</system-reminder>")
    assert repl.state.prompt.startswith("INV-2427")
    assert "/tool <command or path>" in repl.handle("/help")
    assert "unknown command" in repl.handle("/nope")
    assert repl.handle("   ") == ""
    assert repl.handle("/quit") is None
    nothing = tried(repl.handle("nothing here matches zzqx"))
    assert nothing.candidates == [] and nothing.pasted_text is None
    assert "Would paste nothing" in shown(repl.handle("nothing here matches zzqx"))


def test_repl_writes_no_logs_or_session_state(index_path, tmp_path, monkeypatch):
    monkeypatch.setattr(hook, "SHADOW_LOG", tmp_path / "state" / "shadow.jsonl")
    monkeypatch.setattr(hook, "SESSIONS_DIR", tmp_path / "state" / "sessions")
    repl = RecallRepl(index_path)
    repl.handle("where is INV-2427 at?")
    repl.handle("/tool gh issue view INV-3001")
    assert not (tmp_path / "state").exists()


def test_repl_shows_meaning_similarity_for_each_candidate(index_path, monkeypatch):
    found = hook.MeaningOutcome(hook.MeaningState.OK, hook.MeaningResult(hits=[
        hook.meaning_search.MeaningHit(doc_id=CD_NOTE, similarity=0.81, unit="card")], ms=3.0))
    monkeypatch.setattr(hook, "meaning_outcome", lambda prompt, cache=None, timeout=0: found)
    reply = RecallRepl(index_path).handle("where is INV-2427 at?")
    result = tried(reply)
    assert result.meaning == "ok"
    assert result.candidates[0].similarity == 0.81
    assert "Meaning search is down" not in shown(reply)


def test_piped_lines_are_echoed_and_answered(index_path):
    from ccmem.ui.tryout import run_lines

    printed: list[str] = []
    run_lines(RecallRepl(index_path), Ui(plain=True, width=120),
              ["where is INV-2427 at?\n", "/cue\n", "/quit\n", "never read\n"],
              printed.append, details=False)
    text = "\n".join(printed)
    assert "mem> where is INV-2427 at?" in text and "Would paste 1" in text
    assert "prompt: where is INV-2427 at?" in text
    assert "never read" not in text
