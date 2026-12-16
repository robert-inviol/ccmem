"""Relevance scoring, the paste rule, the usefulness record and outcome judging.

Units are scored with the fixed test weights from conftest; the fitted weights file is only
checked for shape. The model is replaced by a stub, transcripts, logs, indexes and the
usefulness record live under tmp_path."""

import dataclasses
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from test_meaning import (
    INGEST,
    ITEMS,
    OTHER_SESSION,
    SESSION_ID,
    SUMMARY,
    build,
    outcome,
)

from ccmem import hook, llm, relevance
from ccmem.activity import read_jsonl
from ccmem.lexical import LexicalHit, LexicalIndex
from ccmem.meaning import item_key
from ccmem.outcomes import judge_and_record
from ccmem.relevance import (
    FEATURES_WITH_MEANING,
    FEATURES_WITHOUT_MEANING,
    LogisticModel,
    RelevanceWeights,
    Signals,
    UnitKind,
    item_unit_id,
    read_weights,
    score,
    sigmoid,
)
from ccmem.types import Cue
from ccmem.ui import outcomes as ui_outcomes
from ccmem.usefulness import (
    NEUTRAL,
    JudgedBy,
    Judgement,
    Outcome,
    read_judgements,
    record_judgements,
    totals,
    usefulness,
    usefulness_of,
)

ITEM_UNITS = [item_unit_id(OTHER_SESSION, line) for line in ITEMS]


@pytest.fixture
def projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from test_meaning import write_notes

    projects = tmp_path / "projects"
    write_notes(projects)
    monkeypatch.setattr(hook, "PROJECTS_ROOT", projects)
    return projects


@pytest.fixture
def index(projects: Path, tmp_path: Path) -> Path:
    return build(projects, tmp_path / "shadow-index.sqlite")


def recall(index: Path, cue: Cue, meaning: hook.MeaningOutcome | None,
           weights: RelevanceWeights | None = None, shown: frozenset[str] = frozenset()
           ) -> hook.Recall:
    lexical = LexicalIndex.open_read_only(index)
    try:
        return hook.recall(lexical, cue, shown, SESSION_ID, True, meaning, weights=weights)
    finally:
        lexical.db.close()


def signals(**changes) -> Signals:
    base = Signals(kind=UnitKind.STATE, keyword_strength=0.0, cue_keyword_strength=0.0,
                   name_in_prompt=False, name_in_tools_only=False, names_matched=0,
                   item_names_match=False, item_shared_words=0.0, age_days=0.0)
    return dataclasses.replace(base, **changes)


def judgement(unit_id: str, outcome_: Outcome, session: str = "s1", paste: str = "p1",
              reason: str = "it was beside the point", ts: str = "2026-11-29T09:00:00+13:00"
              ) -> Judgement:
    return Judgement(paste_id=paste, unit_id=unit_id, session_id=session, paste_ts=ts,
                     outcome=outcome_, reason=reason, evidence_uuid="", judged_by=JudgedBy.MODEL,
                     judged_at=ts)


# --------------------------------------------------------------------------- scoring


def test_probability_is_the_logistic_of_the_weighted_features(test_weights):
    unit = signals(name_in_prompt=True, keyword_strength=2.0, unit_similarity=0.75,
                   document_similarity=0.70, usefulness=math.log(0.25 / 0.75))
    scored = score(unit, test_weights, with_meaning=True, similarity_floor=0.6)
    assert scored.features["unit_similarity"] == pytest.approx(2.0)
    assert scored.features["document_similarity"] == pytest.approx(1.0)
    assert scored.features["keyword_strength"] == pytest.approx(1.0)
    logit = -4.0 + 1.0 * 2.0 + 0.5 * 1.0 + 4.0 + 1.0 * 1.0 + math.log(1 / 3)
    assert scored.probability == pytest.approx(sigmoid(logit))
    down = score(unit, test_weights, with_meaning=False, similarity_floor=0.6)
    assert "unit_similarity" not in down.features
    missing = score(signals(), test_weights, with_meaning=True, similarity_floor=0.6)
    assert missing.features["unit_similarity"] == pytest.approx((0.6 - 0.65) / 0.05)


def test_the_fitted_weights_cover_every_feature_and_choose_one_bar():
    weights = read_weights(relevance.WEIGHTS_PATH)
    assert set(weights.with_meaning.weights) == set(FEATURES_WITH_MEANING)
    assert set(weights.without_meaning.weights) == set(FEATURES_WITHOUT_MEANING)
    assert 0 < weights.bar < 1 and 0 < weights.bar_without_meaning < 1
    assert 0 <= weights.relative < 1 and weights.ceiling_chars <= 10_000
    assert weights.usefulness_weight > 0


def unit(unit_id: str, probability: float, doc_id: str = INGEST) -> hook.UnitCandidate:
    logit = math.log(probability / (1 - probability))
    return hook.UnitCandidate(unit_id=unit_id, doc_id=doc_id, signals=signals(),
                              score=relevance.Score(probability=sigmoid(logit), features={},
                                                    contributions={}))


def test_one_bar_and_a_relative_drop_decide_each_unit(test_weights):
    units = [unit("a", 0.9), unit("b", 0.5), unit("c", 0.4), unit("d", 0.2),
             unit("e", 0.95, doc_id="episodes/" + SESSION_ID + "/0-0-0.md"), unit("f", 0.85)]
    decisions = hook.choose_units(units, {"f"}, SESSION_ID, test_weights, inject=True)
    assert decisions == {"a": None, "b": None, "c": hook.SkipReason.FAR_BELOW_BEST,
                         "d": hook.SkipReason.TOO_WEAK, "e": hook.SkipReason.OWN_SESSION,
                         "f": hook.SkipReason.ALREADY_SHOWN}
    off = hook.choose_units(units, set(), SESSION_ID, test_weights, inject=False)
    assert set(off.values()) == {hook.SkipReason.PASTING_OFF}


PAST = "cccccccc-1111-2222-3333-444444444444"
PAST_DOC = f"episodes/{PAST}/0-0-0.md"


def item_unit(text: str, probability: float = 0.8, kind: UnitKind = UnitKind.FACT,
              session: str = PAST, **changes) -> hook.UnitCandidate:
    item = hook.SummaryItem(kind=kind.value, text=text)
    return dataclasses.replace(unit(item_unit_id(session, item.line), probability,
                                    doc_id=f"episodes/{session}/0-0-0.md"),
                               item=item, signals=signals(kind=kind, **changes))


def decide(units, scope=hook.CueScope(), shown=frozenset(), weights=None):
    return hook.choose_units(units, set(shown), SESSION_ID, weights, True, scope=scope)


def test_open_threads_and_items_about_other_tickets_or_prs_are_not_pasted(test_weights):
    units = [item_unit("Waiting on carol's approval.", kind=UnitKind.OPEN_THREAD),
             item_unit("Verdict on PR #849: approve."),
             item_unit("INV-3154 asks for movement figures."),
             item_unit("PR #1055 needs a lock check."),
             item_unit("Review by reading the diff with gh.")]
    scope = hook.CueScope(work_items=frozenset({"#1055"}))
    decisions = decide(units, scope, weights=test_weights)
    assert [decisions[u.unit_id] for u in units] == [
        hook.SkipReason.OPEN_THREAD, hook.SkipReason.OTHER_WORK, hook.SkipReason.OTHER_WORK,
        None, None]


def test_a_name_in_tool_calls_counts_for_a_summary_item_only_when_the_item_names_it():
    match = hook.DocumentMatch(PAST_DOC, prompt_hit=None, meaning=None, cue_hit=LexicalHit(
        note_id=PAST_DOC, score=1.0, entity_hits=("ticket:INV-77",), strong_tier=True, bm25=1.0))
    searched = hook.SearchedCue(documents=[match], prompt_terms=2, cue_terms=4,
                                similarity_floor=0.5)
    day = hook.today()

    def item_signals(text: str) -> Signals:
        return hook.unit_signals(match, searched, UnitKind.FACT, day, None,
                                 hook.SummaryItem("fact", text), NEUTRAL)

    named, other = item_signals("INV-77 deploys first."), item_signals("Merge #753 first.")
    assert named.name_in_tools_only and named.item_names_match
    assert not other.name_in_tools_only and not other.item_names_match
    note = hook.unit_signals(match, searched, UnitKind.RULE, day, None, None, NEUTRAL)
    assert note.name_in_tools_only


def test_a_note_from_another_project_needs_a_name_match(test_weights):
    home, own, other = ("-home-x/memory/rule.md", "-home-x-src-hive/memory/rule.md",
                        "-workspaces-gateway/memory/never_push.md")
    named = dataclasses.replace(unit("-workspaces-gateway/memory/named.md", 0.8),
                                signals=signals(names_matched=1))
    units = [unit(home, 0.8, doc_id=home), unit(own, 0.8, doc_id=own),
             unit(other, 0.8, doc_id=other),
             dataclasses.replace(named, doc_id=named.unit_id)]
    scope = hook.CueScope(own_folder="-home-x-src-hive/memory")
    assert decide(units, scope, weights=test_weights) == {
        home: None, own: None, other: hook.SkipReason.OTHER_PROJECT, named.unit_id: None}
    assert set(decide(units, weights=test_weights).values()) == {None}


def test_a_short_prompt_needs_a_close_meaning_or_a_name_match(test_weights):
    far = dataclasses.replace(unit("far", 0.8), signals=signals(document_similarity=0.66))
    close = dataclasses.replace(unit("close", 0.8), signals=signals(document_similarity=0.75))
    named = dataclasses.replace(unit("named", 0.8), signals=signals(name_in_prompt=True))
    units = [far, close, named]
    short = decide(units, hook.CueScope(prompt_words=1), weights=test_weights)
    assert short == {"far": hook.SkipReason.SHORT_PROMPT, "close": None, "named": None}
    assert set(decide(units, hook.CueScope(prompt_words=4), weights=test_weights).values()) == {
        None}


def test_a_unit_its_last_sessions_only_ignored_needs_a_name_in_the_prompt(test_weights):
    stale = dataclasses.replace(unit("stale", 0.8), ignored_streak=3)
    asked = dataclasses.replace(stale, unit_id="asked", signals=signals(name_in_prompt=True))
    assert decide([stale, asked], weights=test_weights) == {
        "stale": hook.SkipReason.KEEPS_BEING_IGNORED, "asked": None}
    days = [f"2026-11-2{n}T09:00:00+13:00" for n in range(5)]
    history = [judgement("u", Outcome.USED, session="s0", ts=days[0]),
               *(judgement("u", Outcome.IGNORED, session=f"s{n}", paste=f"p{n}", ts=days[n])
                 for n in range(1, 4))]
    assert usefulness(history).ignored_streak == 3
    used_last = [*history, judgement("u", Outcome.USED, session="s4", paste="p4", ts=days[4])]
    assert usefulness(used_last).ignored_streak == 0


def test_only_the_best_few_items_of_a_past_session_paste(test_weights):
    units = [item_unit(f"Lesson {n}.", probability=0.9 - n / 100) for n in range(4)]
    first = decide(units, weights=test_weights)
    assert [first[u.unit_id] for u in units] == [None, None, hook.SkipReason.SUMMARY_FULL,
                                                 hook.SkipReason.SUMMARY_FULL]
    later = decide(units[2:], shown={u.unit_id for u in units[:2]}, weights=test_weights)
    assert [later[u.unit_id] for u in units[2:]] == [None, hook.SkipReason.SUMMARY_FULL]


def test_the_session_memory_folder_comes_from_the_transcript_path(monkeypatch, tmp_path):
    monkeypatch.setattr(hook, "PROJECTS_ROOT", tmp_path)
    transcript = tmp_path / "-home-x-src-hive" / "s.jsonl"
    assert hook.session_memory_folder({"transcript_path": str(transcript)},
                                      "/tmp/scratch") == "-home-x-src-hive/memory"
    assert hook.session_memory_folder({}, "/home/x/src/hive") == "-home-x-src-hive/memory"


def test_units_below_a_shown_best_unit_stay_below_it(test_weights):
    units = [unit("a", 0.9), unit("b", 0.4)]
    assert hook.choose_units(units, set(), SESSION_ID, test_weights, True)["b"] is (
        hook.SkipReason.FAR_BELOW_BEST)
    assert hook.choose_units(units, {"a"}, SESSION_ID, test_weights, True)["b"] is (
        hook.SkipReason.FAR_BELOW_BEST)


def test_summary_items_paste_one_by_one_under_their_header(index, test_weights):
    sims = {item_key(ITEMS[0]): 0.85, item_key(ITEMS[1]): 0.9, item_key(ITEMS[2]): 0.6}
    found = recall(index, Cue(prompt="restart"), outcome((SUMMARY, 0.8), items=sims))
    [summary] = found.pasted
    assert [u.unit_id for u in summary.pasted_units] == [ITEM_UNITS[1], ITEM_UNITS[0]]
    lines = summary.text.split("\n")
    assert lines[0].startswith('[memory recall: past session "Gateway rollout", 2026-11-20')
    assert lines[1:3] == [ITEMS[1], ITEMS[0]]
    assert lines[3] == f"[that session: `mem session {OTHER_SESSION}`]"
    later = recall(index, Cue(prompt="restart"), outcome((SUMMARY, 0.8), items=sims),
                   shown=frozenset(ITEM_UNITS[:2]))
    assert later.pasted == []
    assert later.candidates[0].decisions[ITEM_UNITS[0]] is hook.SkipReason.ALREADY_SHOWN


def test_units_fill_the_ceiling_best_first_and_whole(index, test_weights):
    sims = {item_key(line): 0.9 for line in ITEMS}
    cue = Cue(prompt="deploy order for the gateway")
    roomy = recall(index, cue, outcome((SUMMARY, 0.9), (INGEST, 0.9), items=sims))
    whole = roomy.additional_context()
    assert whole is not None and whole.count("[memory recall: ") == 2
    tight = dataclasses.replace(test_weights, ceiling_chars=len(whole) - 1)
    cut = recall(index, cue, outcome((SUMMARY, 0.9), (INGEST, 0.9), items=sims), tight)
    text = cut.additional_context()
    assert text is not None and len(text) <= len(whole) - 1
    skipped = [u for c in cut.candidates for u, d in c.decisions.items()
               if d is hook.SkipReason.NO_ROOM]
    assert skipped and all(line in whole for line in text.split("\n"))


# ------------------------------------------------------------------------- usefulness


def test_usefulness_starts_neutral_and_is_smoothed_per_session():
    assert NEUTRAL.rate == 0.5 and NEUTRAL.log_odds == 0.0
    assert usefulness([judgement("u", Outcome.IGNORED)]).rate == pytest.approx(1 / 2.5)
    assert usefulness([judgement("u", Outcome.CONTRADICTED)]).rate == pytest.approx(1 / 4)
    once = usefulness([judgement("u", Outcome.USED)])
    flood = usefulness([judgement("u", Outcome.USED, paste=f"p{n}") for n in range(10)])
    assert once.rate == flood.rate == pytest.approx(2 / 3)
    assert flood.pasted == 10 and flood.used == 10
    spread = usefulness([judgement("u", Outcome.USED, session=f"s{n}") for n in range(3)])
    assert spread.rate == pytest.approx(4 / 5)
    mixed = usefulness([judgement("u", Outcome.USED), judgement("u", Outcome.IGNORED, paste="p2")])
    assert mixed.rate == pytest.approx(1.5 / (2 + 0.5 + 0.25))


def test_a_contradicted_unit_is_kept_marked_disputed_and_scores_lower(index, private_usefulness):
    cue = Cue(prompt="deploy order for the gateway")
    before = recall(index, cue, outcome((INGEST, 0.81)))
    record_judgements(private_usefulness, [judgement(
        INGEST, Outcome.CONTRADICTED, session="cccccccc-0000", reason="the analyser now goes first",
        ts="2026-11-29T10:00:00+13:00")])
    after = recall(index, cue, outcome((INGEST, 0.81)))
    assert after.candidates[0].probability < before.candidates[0].probability
    assert after.candidates[0].best_unit.dispute is not None
    text = after.additional_context()
    assert text is not None
    assert ("Disputed: on 29 Nov a session found the analyser now goes first "
            "(session cccccccc).") in text
    assert read_judgements(private_usefulness, unit_ids=[INGEST])[0].outcome is Outcome.CONTRADICTED
    assert usefulness_of(private_usefulness, [INGEST])[INGEST].dispute is not None


# --------------------------------------------------------------------------- judging


PASTE_TS = "2026-11-29T13:00:04+13:00"


def at(seconds: int) -> str:
    moment = datetime(2026, 11, 29, 0, 0, 4, tzinfo=UTC) + timedelta(seconds=seconds)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def transcript(projects: Path, note_path: Path) -> Path:
    path = projects / "-home-x" / f"{SESSION_ID}.jsonl"
    records = [
        {"type": "user", "uuid": "u0", "timestamp": at(-60), "cwd": "/x",
         "message": {"role": "user", "content": "an earlier question"}},
        {"type": "user", "uuid": "u1", "timestamp": at(0), "cwd": "/x",
         "message": {"role": "user", "content": "what is the deploy order for the gateway?"}},
        {"type": "assistant", "uuid": "a1", "timestamp": at(2), "message": {"content": [
            {"type": "tool_use", "name": "Read", "input": {"file_path": str(note_path)}}]}},
        {"type": "assistant", "uuid": "a2", "timestamp": at(5), "message": {"content": [
            {"type": "text", "text": "I checked the pipeline: the analyser now deploys first."}]}},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def shadow_log(tmp_path: Path, hits: list[dict]) -> Path:
    log = tmp_path / "shadow.jsonl"
    record = {"id": "paste1", "ts": PASTE_TS, "session_id": SESSION_ID, "event": "UserPromptSubmit",
              "cue": "what is the deploy order for the gateway?", "hits": hits,
              "injected": [hit["note_id"] for hit in hits]}
    log.write_text(json.dumps(record) + "\n")
    return log


def stub_judge(monkeypatch: pytest.MonkeyPatch, answers: list[dict]) -> list[str]:
    calls: list[str] = []

    def run_structured(system_prompt, stdin_text, schema, timeout=0):
        calls.append(stdin_text)
        return {"structured_output": {"units": answers},
                "usage": {"input_tokens": 100, "output_tokens": 20}, "total_cost_usd": 0.002}

    monkeypatch.setattr(llm, "run_structured", run_structured)
    return calls


def test_outcomes_are_judged_by_rule_first_then_by_the_model(index, projects, tmp_path,
                                                             monkeypatch, private_usefulness):
    transcript(projects, projects / INGEST)
    log = shadow_log(tmp_path, [{"note_id": INGEST, "units": [INGEST]},
                                {"note_id": SUMMARY, "units": [ITEM_UNITS[1]]}])
    calls = stub_judge(monkeypatch, [{"unit": "U1", "outcome": "contradicted",
                                      "reason": "the analyser now deploys first",
                                      "evidence": "r4"}])
    run = judge_and_record([SESSION_ID], log, private_usefulness, projects, index,
                           tmp_path / "cache", reason="test")
    assert not run.failures and run.pastes == 1 and run.by_rule == 1
    [model_input] = calls
    assert "[U1] from past session \"Gateway rollout\": " + ITEMS[1] in model_input
    assert "an earlier question" not in model_input
    assert "the analyser now deploys first" in model_input
    stored = {j.unit_id: j for j in read_judgements(private_usefulness)}
    assert stored[INGEST].outcome is Outcome.USED and stored[INGEST].judged_by is JudgedBy.RULE
    assert stored[INGEST].evidence_uuid == "a1"
    item = stored[ITEM_UNITS[1]]
    assert item.outcome is Outcome.CONTRADICTED and item.judged_by is JudgedBy.MODEL
    assert item.evidence_uuid == "a2" and item.paste_id == "paste1"
    [logged] = [r for r in read_jsonl(relevance_activity()) if r["activity"] == "outcomes_judged"]
    assert (logged["used"], logged["ignored"], logged["contradicted"]) == (1, 0, 1)
    assert logged["model_calls"] == 1 and logged["cost_usd"] == 0.002 and logged["failures"] == []
    again = judge_and_record([SESSION_ID], log, private_usefulness, projects, index,
                             tmp_path / "cache")
    assert again.usage.cached == 1 and again.usage.calls == 0 and len(calls) == 1


def relevance_activity() -> Path:
    from ccmem import activity

    return activity.ACTIVITY_LOG


def test_a_failed_judgement_is_logged_and_stores_nothing(index, projects, tmp_path,
                                                         private_usefulness):
    transcript(projects, projects / "elsewhere.md")
    log = shadow_log(tmp_path, [{"note_id": INGEST, "units": [INGEST]}])
    run = judge_and_record([SESSION_ID], log, private_usefulness, projects, index,
                           tmp_path / "cache")
    assert len(run.failures) == 1 and read_judgements(private_usefulness) == []
    [logged] = [r for r in read_jsonl(relevance_activity()) if r["activity"] == "outcomes_judged"]
    assert len(logged["failures"]) == 1


def test_a_summary_paste_logged_without_its_items_is_skipped(index, projects, tmp_path,
                                                             private_usefulness):
    transcript(projects, projects / INGEST)
    log = shadow_log(tmp_path, [{"note_id": SUMMARY}])
    run = judge_and_record([SESSION_ID], log, private_usefulness, projects, index,
                           tmp_path / "cache")
    assert run.units == 0 and run.failures == []
    assert run.skipped and "not logged" in run.skipped[0]


def test_views_read_outcomes_per_pasted_document(private_usefulness):
    records = [{"id": "p1", "ts": PASTE_TS, "session_id": "s1", "injected": [INGEST, SUMMARY],
                "hits": [{"note_id": INGEST, "units": [INGEST], "probability": 0.61},
                         {"note_id": SUMMARY, "units": ITEM_UNITS[:2]}]},
               {"id": "p2", "ts": PASTE_TS, "session_id": "s2", "injected": [INGEST],
                "hits": [{"note_id": INGEST}]}]
    record_judgements(private_usefulness, [
        judgement(INGEST, Outcome.USED, paste="p1"),
        judgement(ITEM_UNITS[0], Outcome.IGNORED, paste="p1"),
        judgement(ITEM_UNITS[1], Outcome.CONTRADICTED, paste="p1",
                  reason="the gateway now deploys second"),
        judgement(INGEST, Outcome.IGNORED, paste="p2", session="s2"),
        judgement(INGEST, Outcome.USED, paste="elsewhere", session="s3")])
    found = ui_outcomes.outcome_by_paste(ui_outcomes.judgements(records))
    assert found[("p1", INGEST)].outcome == "used"
    assert found[("p1", SUMMARY)].outcome == "contradicted"
    assert found[("p1", SUMMARY)].reason == "the gateway now deploys second (2 items judged)"
    assert found[("p2", INGEST)].outcome == "ignored"
    assert len(found) == 3
    [dispute] = ui_outcomes.disputes(records)
    assert dispute.document_id == SUMMARY
    assert ui_outcomes.relevance(records[0]["hits"][0]) == 0.61
    t = totals(private_usefulness)
    assert (t.pasted, t.used, t.ignored, t.contradicted, t.sessions) == (5, 2, 2, 1, 3)
    assert [r.unit_id for r in t.disputed] == [ITEM_UNITS[1]]


def test_relevance_weights_round_trip(test_weights):
    assert RelevanceWeights.from_json(test_weights.to_json()) == test_weights
    assert isinstance(test_weights.with_meaning, LogisticModel)


NEWER = "dddddddd-1111-2222-3333-444444444444"
NEWEST = "eeeeeeee-1111-2222-3333-444444444444"
SKILL_PATH = "The pulse cleanup skill lives at ~/.claude/skills/pulse-cleanup."


def item_vector_store(tmp_path: Path, vectors: dict[str, list[float]]) -> Path:
    """A meaning vectors store holding the given summary items' vectors, by unit id."""
    import numpy as np

    from ccmem.vectors import open_store

    store = tmp_path / "vectors.sqlite"
    db = open_store(store)
    for unit_id, raw in vectors.items():
        folder, _, key = unit_id.partition(relevance.ITEM_UNIT_MARK)
        vector = np.asarray(raw, dtype=np.float32)
        vector /= np.linalg.norm(vector)
        db.execute("INSERT INTO unit VALUES (?,?,?,?,?)",
                   (f"{folder}/0-0-0.md#item:{key}", f"{folder}/0-0-0.md", f"item:{key}", "x",
                    vector.tobytes()))
    db.commit()
    db.close()
    return store


def near_copy_items(tmp_path: Path):
    """The same lesson in three past sessions, near in meaning, and a different lesson."""
    copies = [item_unit(SKILL_PATH, probability=p, session=s)
              for s, p in ((PAST, 0.9), (NEWER, 0.7), (NEWEST, 0.6))]
    other = item_unit("Bounces move to the pulse failures folder.", probability=0.8)
    store = item_vector_store(tmp_path, {copies[0].unit_id: [1.0, 0.0, 0.0],
                                         copies[1].unit_id: [1.0, 0.2, 0.0],
                                         copies[2].unit_id: [1.0, 0.0, 0.2],
                                         other.unit_id: [0.3, 1.0, 0.0]})
    days = {f"episodes/{s}/0-0-0.md": datetime(2026, 11, d, tzinfo=UTC).date()
            for s, d in ((PAST, 20), (NEWER, 25), (NEWEST, 28))}
    return copies, other, store, days


def test_of_near_copy_items_from_several_sessions_only_the_newest_pastes(tmp_path,
                                                                         test_weights):
    copies, other, store, days = near_copy_items(tmp_path)
    decisions = decide([*copies, other], weights=test_weights)
    hook.drop_near_copy_items([*copies, other], decisions, set(), days, store)
    assert [decisions[u.unit_id] for u in copies] == [hook.SkipReason.NEAR_COPY_ITEM] * 2 + [None]
    assert decisions[other.unit_id] is None


def test_a_near_copy_of_an_item_already_in_context_is_not_pasted(tmp_path, test_weights):
    copies, other, store, days = near_copy_items(tmp_path)
    shown = {copies[0].unit_id}
    decisions = decide([*copies[1:], other], shown=shown, weights=test_weights)
    hook.drop_near_copy_items([*copies[1:], other], decisions, shown, days, store)
    assert [decisions[u.unit_id] for u in copies[1:]] == [hook.SkipReason.NEAR_COPY_ITEM] * 2
    assert decisions[other.unit_id] is None


def test_a_session_without_a_transcript_is_logged_as_not_summarised(tmp_path):
    from ccmem.status import SessionNames, activity_line

    assert not hook.start_episode_extraction(SESSION_ID, str(tmp_path / "missing.jsonl"))
    [logged] = [r for r in read_jsonl(relevance_activity()) if r["activity"] == "no_transcript"]
    assert "pastes not judged" in activity_line(logged, SessionNames())
