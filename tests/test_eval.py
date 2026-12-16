import json
from pathlib import Path

import pytest

from ccmem import evaluate as ev
from ccmem import labels as lb
from ccmem.notes import parse_note_text


# ---------------------------------------------------------------- metric functions


def test_recall_at_single_relevant_is_hit_rate():
    assert ev.recall_at(["a", "b", "c"], ["c"], 3) == 1.0
    assert ev.recall_at(["a", "b", "c", "d"], ["d"], 3) == 0.0


def test_recall_at_caps_denominator_at_k():
    got = ["a", "b", "c", "d", "e"]
    assert ev.recall_at(got, ["a", "b", "c", "x"], 3) == 1.0
    assert ev.recall_at(got, ["a", "x"], 3) == 0.5


def test_recall_at_rejects_empty_relevant():
    with pytest.raises(ValueError):
        ev.recall_at(["a"], [], 3)


def test_reciprocal_rank_and_first_rank():
    assert ev.first_relevant_rank(["a", "b", "c"], ["c", "b"]) == 2
    assert ev.reciprocal_rank(["a", "b", "c"], ["c"]) == pytest.approx(1 / 3)
    assert ev.reciprocal_rank(["a"], ["z"]) == 0.0


def test_summary_ignores_no_answer_rows():
    rows = [
        {"got": ["a", "b"], "relevant": ["a"]},
        {"got": ["b", "a"], "relevant": ["a"]},
        {"got": ["a"], "relevant": []},
    ]
    summary = ev.Summary.of(rows)
    assert summary.n == 2
    assert summary.recall3 == 1.0
    assert summary.mrr == pytest.approx(0.75)


def test_percentile_nearest_rank():
    values = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert ev.percentile(values, 0.5) == 3.0
    assert ev.percentile(values, 0.0) == 1.0
    assert ev.percentile(values, 1.0) == 5.0


def test_injection_threshold_keeps_fraction_of_correct_hits():
    scores = [float(i) for i in range(1, 11)]
    threshold = ev.injection_threshold(scores, keep_fraction=0.8)
    assert sum(s >= threshold for s in scores) == 8
    assert ev.injection_threshold([]) is None
    assert ev.injects([9.0, 1.0], threshold)
    assert not ev.injects([], threshold)
    assert not ev.injects([9.0], None)


def test_grid_skips_entity_on_chunks_and_models_only_where_used():
    configs = ev.build_grid("full", with_summaries=True)
    names = {c.name for c in configs}
    assert "r2/entity/Q1" not in names
    assert "r1/bm25/Q2" in names
    assert "r3/hybrid/bge-m3/Q1" in names
    assert not any(c.retriever == ev.Retriever.ENTITY and c.model for c in configs)


def test_llm_sample_is_fixed_and_includes_no_answer_rows():
    labels = [ev.Label(f"m{i}", "missed_recall", "test", "p", (), ("n",)) for i in range(50)]
    labels += [ev.Label(f"p{i}", "paraphrase", "test", "p", (), ("n",)) for i in range(50)]
    labels += [ev.Label("h0", "hand", "test", "p", (), ())]
    first = ev.llm_sample(labels, 20)
    assert [l.id for l in first] == [l.id for l in ev.llm_sample(labels, 20)]
    assert sum(l.set == "missed_recall" for l in first) == 10
    assert "h0" in {l.id for l in first}


def test_run_config_records_rank_and_q1_drops_tool_events():
    seen = []

    def fake_search(cue, retriever, representation, model, k=10):
        seen.append(cue)
        return [ev.Hit("x", 2.0), ev.Hit("n", 1.0)]

    label = ev.Label("l1", "missed_recall", "test", "prompt", ("Bash: ls",), ("n",))
    for kind in ev.CueKind:
        config = ev.Config(ev.Representation.R1_BODY, ev.Retriever.BM25, None, kind)
        (row,) = ev.run_config(config, [label], fake_search)
        assert row["rank"] == 2
    assert seen[0].tool_events == [] and seen[1].tool_events == ["Bash: ls"]


# ---------------------------------------------------------------- label mining


NOTE_A = """---
name: project-cd-iteration
description: events-ingestion CD on content hashes
---
INV-2427 iteration 2 is PR #711. Pipeline file azure-pipelines-cd-hash.yaml.
"""
NOTE_B = """---
name: reference-bus
description: bus route notes
---
The 70 bus leaves from stop 7142 on the north side.
"""


def _record(kind, session, timestamp, content, **extra):
    record = {"type": kind, "sessionId": session, "timestamp": timestamp,
              "message": {"role": kind, "content": content}}
    record.update(extra)
    return json.dumps(record)


def _human(session, timestamp, text):
    return _record("user", session, timestamp, text, origin={"kind": "human"})


def _tool(session, timestamp, name, tool_input):
    return _record("assistant", session, timestamp,
                   [{"type": "tool_use", "id": "t", "name": name, "input": tool_input}])


@pytest.fixture
def corpus(tmp_path: Path):
    memory = tmp_path / "-home-vscode" / "memory"
    memory.mkdir(parents=True)
    notes = []
    for filename, text in (("project_cd.md", NOTE_A), ("reference_bus.md", NOTE_B)):
        path = memory / filename
        path.write_text(text)
        notes.append(parse_note_text(text, "-home-vscode/memory", path))
    project = tmp_path / "-home-vscode"
    writer = [
        _human("s-write", "2026-11-01T00:00:00Z", "save a memory about the CD work"),
        _tool("s-write", "2026-11-01T00:00:05Z", "Write", {
            "file_path": "/home/vscode/.claude/projects/-home-vscode/memory/project_cd.md",
            "content": NOTE_A}),
        _tool("s-write", "2026-11-01T00:00:06Z", "Bash", {"command": "gh pr view 711 # INV-2427"}),
    ]
    user = [
        _human("s-use", "2026-11-20T00:00:00Z", "where did we get to?"),
        _tool("s-use", "2026-11-20T00:00:01Z", "Read", {"file_path": "/home/vscode/src/x/README.md"}),
        _tool("s-use", "2026-11-20T00:00:02Z", "Bash", {"command": "gh issue view INV-2427"}),
        _record("user", "s-use", "2026-11-20T00:01:00Z", "Another Claude session says hi",
                origin={"kind": "peer"}),
        _human("s-use", "2026-11-20T00:02:00Z", "<command-name>/model</command-name>"),
        _human("s-use", "2026-10-01T00:00:00Z", "check INV-2427 status"),
    ]
    (project / "s-write.jsonl").write_text("\n".join(writer) + "\n")
    (project / "s-use.jsonl").write_text("\n".join(user) + "\n")
    return tmp_path, notes


def test_scan_finds_turns_tool_events_and_note_writes(corpus):
    root, _ = corpus
    scan = lb.scan_transcripts(root)
    assert scan.note_writes["-home-vscode/memory/project_cd.md"] == "2026-11-01T00:00:05Z"
    assert "s-write" in scan.notes_touched["-home-vscode/memory/project_cd.md"]
    prompts = [t.prompt for t in scan.turns]
    assert "where did we get to?" in prompts
    turn = next(t for t in scan.turns if t.prompt == "where did we get to?")
    assert [e.summary for e in turn.tool_events] == [
        "Read: /home/vscode/src/x/README.md", "Bash: gh issue view INV-2427"]


def test_cue_prompt_filter_drops_commands_and_cross_session_messages():
    assert lb.is_cue_prompt("check INV-2427 status")
    assert not lb.is_cue_prompt("<command-name>/model</command-name>")
    assert not lb.is_cue_prompt("Another Claude session says hi")
    assert not lb.is_cue_prompt("[Cross-session message] hello")
    assert not lb.is_cue_prompt("/commit")
    assert not lb.is_cue_prompt("Contents of /home/vscode/.claude/CLAUDE.md ...")


def test_prompt_text_strips_system_reminders():
    record = {"message": {"content": [
        {"type": "text", "text": "<system-reminder>MEMORY.md says things</system-reminder>do it"}]}}
    assert lb.prompt_text(record) == "do it"


def test_missed_recall_excludes_writer_session_and_uses_prior_tool_events(corpus):
    root, notes = corpus
    scan = lb.scan_transcripts(root)
    candidates = lb.mine_missed_recall(notes, scan, lb.corpus_extractor(notes))
    assert candidates, "expected mined cues"
    assert all(c.session_id == "s-use" for c in candidates)
    by_prompt = {c.prompt: c for c in candidates}
    tool_mention = by_prompt["where did we get to?"]
    assert tool_mention.mention == "tool"
    assert tool_mention.relevant == {"-home-vscode/memory/project_cd.md"}
    assert tool_mention.tool_events == ["Read: /home/vscode/src/x/README.md"]
    prompt_mention = by_prompt["check INV-2427 status"]
    assert prompt_mention.mention == "prompt"
    assert lb.split_for(prompt_mention.timestamp) == "train"
    assert lb.split_for(tool_mention.timestamp) == "test"


def test_shared_entities_beyond_df_limit_are_not_distinctive():
    texts = [f"---\nname: n{i}\ndescription: d\n---\nsee INV-1 and INV-{100 + i}\n" for i in range(7)]
    notes = [parse_note_text(t, "-home-vscode/memory", Path(f"n{i}.md")) for i, t in enumerate(texts)]
    index = lb.build_entity_index(notes, lb.corpus_extractor(notes))
    values = {e.value for e in index.notes_by_entity}
    assert "INV-1" not in values
    assert "INV-100" in values


def test_generic_and_person_entities_are_skipped():
    note = parse_note_text(
        "---\nname: x\ndescription: y\n---\nalice edited index.html and run_backfill_v2.py\n",
        "-home-vscode/memory", Path("x.md"))
    index = lb.build_entity_index([note], lb.corpus_extractor([note]))
    values = {e.value for e in index.notes_by_entity}
    assert "alice" not in values and "index.html" not in values
    assert "run_backfill_v2.py" in values


def test_select_candidates_dedupes_and_caps_per_note():
    def candidate(i, prompt="same prompt", note="n1"):
        return lb.Candidate(f"s{i}", f"2026-11-{10 + i:02d}T00:00:00Z", prompt, [f"Bash: {i}"],
                            {note}, set(), "tool")

    duplicates = [lb.Candidate("s1", "t", "same", [], {"n1"}, set(), "tool") for _ in range(3)]
    assert len(lb.select_candidates(duplicates)) == 1
    many = [candidate(i, prompt=f"prompt {i}") for i in range(12)]
    assert len(lb.select_candidates(many, cap=5)) == 5


def test_quotes_note_detects_pasted_memory():
    note = parse_note_text(NOTE_A, "-home-vscode/memory", Path("project_cd.md"))
    assert lb.quotes_note("fyi: " + note.body, note)
    assert not lb.quotes_note("what is the status of the hash based deploys", note)


def test_summarise_tool_use_is_short():
    assert lb.summarise_tool_use("Bash", {"command": "gh pr view 711\nsecond line"}) == "Bash: gh pr view 711"
    assert lb.summarise_tool_use("Read", {"file_path": "/a/b.py"}) == "Read: /a/b.py"
    assert len(lb.summarise_tool_use("mcp__x__y", {"q": "z" * 500})) == lb.TOOL_EVENT_CHARS
