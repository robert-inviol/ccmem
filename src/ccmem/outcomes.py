"""Judge what became of each memory unit the hook pasted into a session: used, ignored or
contradicted, from the transcript after the paste.

    .venv/bin/python -m ccmem.outcomes session <transcript.jsonl>
    .venv/bin/python -m ccmem.outcomes all

The pastes come from the shadow log: each record that pasted something names, per
document, the units it pasted (a note's card, or summary items). For each paste the
transcript from the paste on (the session's own, or the subagent's) is digested with
ccmem.episodes.build_digest, which redacts every line, and cut to SLICE_LINES lines.

Deterministic signals come first: a tool call that opens the pasted note's file, or runs
`mem session` on the pasted summary's session, means the unit was used; a paste with
nothing after it was ignored. The remaining units of a paste go to Haiku in one call (via
llm._cached_call), with the paste text and the transcript slice, which returns an outcome,
a one-line reason and the transcript line the judgement rests on. Messages from the user right
after the paste that read like a correction are pointed out to the model.

Judgements are stored in the usefulness record (ccmem.usefulness). Each run is logged to
the activity log as `outcomes_judged`. The session-end and compaction summariser job
(ccmem.episodes session) runs this after it extracts the session's summary.
"""

from __future__ import annotations

import argparse
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ccmem.activity import Activity, local_now, log_activity, read_jsonl
from ccmem.episodes import SPEAKER, DigestLine, build_digest
from ccmem.llm import LlmCallError, Usage, _cached_call
from ccmem.paths import DATA_DIR, PROJECTS_ROOT, SHADOW_INDEX_PATH
from ccmem.redact import redact_text
from ccmem.relevance import item_unit_id
from ccmem.vocabulary import LOCAL
from ccmem.usefulness import (
    USEFULNESS_PATH,
    JudgedBy,
    Judgement,
    Outcome,
    record_judgements,
)

OUTCOME_CACHE = DATA_DIR / "cache" / "outcomes"
SLICE_LINES = 60
SLICE_CHARS = 14_000
LEAD_SECONDS = 2.0
"""The slice starts this long before the logged paste time, so it holds the prompt or tool
call the paste came with."""
CORRECTION_WINDOW_LINES = 12
JUDGE_CONCURRENCY = 4
_CORRECTION = re.compile(
    r"\b(no[,.!]|wrong|incorrect|not (?:right|true|correct)|that'?s not|isn'?t (?:right|true)|"
    r"out of date|outdated|stale|actually|you'?re mistaken|didn'?t happen)",
    re.IGNORECASE)

USER = LOCAL.user_label

JUDGE_PROMPT = f"""\
You audit a coding agent's memory. A hook pasted memory units (notes or items from summaries \
of past sessions) into a Claude Code session. On stdin are the pasted units, labelled U1, \
U2, ..., then the session transcript from the moment of the paste: {SPEAKER} lines are what \
{USER} typed, CLAUDE lines are Claude's replies, TOOL lines are tool calls, each with a \
reference like [r12].

For each unit you are asked about, judge what became of it:
- used: Claude relied on it: repeated or applied its facts, followed its rule, opened the \
note it points to, or skipped an investigation it made unnecessary.
- ignored: it played no visible part in what Claude did or said (also when it was beside \
the point).
- contradicted: Claude or {USER} found it wrong or out of date: Claude checked and found the \
code, system or state differs, or {USER} corrected Claude right after Claude acted on it.

Give a one-line reason in plain words naming what happened (for contradicted: what was \
found, as a clause that completes "a session found ..."), and the reference of the \
transcript line the judgement rests on (empty when there is none, as for most ignored \
units)."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "units": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "unit": {"type": "string"},
                    "outcome": {"type": "string", "enum": [o.value for o in Outcome]},
                    "reason": {"type": "string"},
                    "evidence": {"type": "string"},
                },
                "required": ["unit", "outcome", "reason", "evidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["units"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class PastedUnit:
    unit_id: str
    doc_id: str
    text: str
    """The unit as pasted now, redacted."""
    note_path: Path | None = None
    summary_session: str | None = None


@dataclass
class PasteRecord:
    paste_id: str
    ts: str
    session_id: str
    agent_id: str | None
    units: list[PastedUnit]
    legacy_documents: list[str] = field(default_factory=list)
    """Summary documents pasted before the log named which items were pasted."""


@dataclass
class JudgeRun:
    """What one judgement run did."""

    sessions: int = 0
    pastes: int = 0
    units: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)
    by_rule: int = 0
    skipped: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    judgements: list[Judgement] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    seconds: float = 0.0


# ---------------------------------------------------------------------- pastes


def paste_units(index: Any, record: dict[str, Any]) -> tuple[list[PastedUnit], list[str]]:
    """The units one shadow-log record pasted, rebuilt from the notes index, and the summary
    documents whose pasted items were not logged."""
    from ccmem import hook

    units: list[PastedUnit] = []
    legacy: list[str] = []
    hits = {hit["note_id"]: hit for hit in record.get("hits", [])}
    for doc_id in record.get("injected") or []:
        logged = hits.get(doc_id, {}).get("units")
        source = hook.document_source(index, doc_id)
        if isinstance(source, hook.SkipReason):
            continue
        if isinstance(source, hook.NoteSource):
            units.append(PastedUnit(unit_id=doc_id, doc_id=doc_id,
                                    text=redact_text(hook.note_text(source)).text,
                                    note_path=source.path))
            continue
        if logged is None:
            legacy.append(doc_id)
            continue
        by_unit = {item_unit_id(source.session_id, item.line): item for item in source.items}
        for unit_id in logged:
            item = by_unit.get(unit_id)
            if item is not None:
                units.append(PastedUnit(
                    unit_id=unit_id, doc_id=doc_id,
                    text=redact_text(f'from past session "{source.title}": {item.line}').text,
                    summary_session=source.session_id))
    return units, legacy


def session_pastes(shadow_log: Path, session_id: str, index_path: Path = SHADOW_INDEX_PATH
                   ) -> list[PasteRecord]:
    from ccmem.lexical import LexicalIndex

    records = [r for r in read_jsonl(shadow_log)
               if r.get("session_id") == session_id and r.get("injected")]
    if not records:
        return []
    index = LexicalIndex.open_read_only(index_path)
    try:
        pastes = []
        for record in records:
            units, legacy = paste_units(index, record)
            pastes.append(PasteRecord(paste_id=record["id"], ts=record["ts"],
                                      session_id=session_id, agent_id=record.get("agent_id"),
                                      units=units, legacy_documents=legacy))
        return pastes
    finally:
        index.db.close()


# ------------------------------------------------------------------ transcript


def transcript_for(session_id: str, agent_id: str | None,
                   projects_root: Path = PROJECTS_ROOT) -> Path | None:
    pattern = (f"*/{session_id}/subagents/agent-{agent_id}.jsonl" if agent_id
               else f"*/{session_id}.jsonl")
    return next(iter(projects_root.glob(pattern)), None)


def moment(ts: str) -> float:
    return datetime.fromisoformat(ts).timestamp()


def slice_after(lines: list[DigestLine], ts: str) -> list[DigestLine]:
    """The digest lines from LEAD_SECONDS before ts on, at most SLICE_LINES lines and
    SLICE_CHARS characters."""
    start = moment(ts) - LEAD_SECONDS
    chosen: list[DigestLine] = []
    size = 0
    for line in lines:
        if not line.timestamp or moment(line.timestamp) < start:
            continue
        size += len(line.text) + 8
        if chosen and (len(chosen) >= SLICE_LINES or size > SLICE_CHARS):
            break
        chosen.append(line)
    return chosen


def digest_lines(transcript: Path, subagent: bool) -> list[DigestLine]:
    digest = build_digest(transcript, include_sidechain=subagent)
    return [line for segment in digest.segments for line in segment.lines]


# --------------------------------------------------------------------- judging


@dataclass(frozen=True)
class RuleOutcome:
    outcome: Outcome
    reason: str
    evidence: str


def rule_outcome(unit: PastedUnit, after: list[DigestLine]) -> RuleOutcome | None:
    """A deterministic judgement: a tool call that opens the pasted note or shows the
    pasted summary's session means used."""
    for line in after:
        if not line.text.startswith("TOOL "):
            continue
        if unit.note_path is not None and (str(unit.note_path) in line.text
                                           or unit.note_path.name in line.text):
            return RuleOutcome(Outcome.USED, "Claude opened the pasted note", line.record_uuid)
        if unit.summary_session and f"mem session {unit.summary_session[:8]}" in line.text:
            return RuleOutcome(Outcome.USED, "Claude opened the pasted session's summary",
                               line.record_uuid)
    return None


def correction_hints(after: list[DigestLine]) -> list[str]:
    """References of the user's messages soon after the paste that read like a correction."""
    hints = []
    for line in after[1:CORRECTION_WINDOW_LINES]:
        if line.text.startswith(SPEAKER) and _CORRECTION.search(line.text):
            hints.append(line.ref)
    return hints


def judge_input(paste: PasteRecord, asked: list[tuple[str, PastedUnit]],
                after: list[DigestLine]) -> str:
    units = "\n".join(f"[{label}] {unit.text}" for label, unit in asked)
    transcript = "\n".join(f"[{line.ref}] {line.text}" for line in after)
    hints = correction_hints(after)
    hint_text = (f"\n\nNOTE: {USER}'s messages at {', '.join(hints)} may be corrections; "
                 "judge whether they concern a pasted unit." if hints else "")
    return (f"PASTED UNITS (judge each of {', '.join(label for label, _ in asked)}):\n{units}"
            f"\n\nTRANSCRIPT FROM THE PASTE ON:\n{transcript}{hint_text}")


def judge_paste(paste: PasteRecord, after: list[DigestLine], usage: Usage,
                lock: threading.Lock, cache_dir: Path = OUTCOME_CACHE) -> list[Judgement]:
    """Judgements for every unit of one paste: deterministic ones first, one model call
    for the rest. Raises LlmCallError when the model call fails."""
    now = local_now()
    by_ref = {line.ref: line.record_uuid for line in after}

    def judged(unit: PastedUnit, outcome: Outcome, reason: str, evidence: str,
               by: JudgedBy) -> Judgement:
        return Judgement(paste_id=paste.paste_id, unit_id=unit.unit_id,
                         session_id=paste.session_id, paste_ts=paste.ts, outcome=outcome,
                         reason=reason.strip(), evidence_uuid=evidence, judged_by=by,
                         judged_at=now)

    judgements: list[Judgement] = []
    asked: list[tuple[str, PastedUnit]] = []
    later = [line for line in after if moment(line.timestamp) >= moment(paste.ts) - 0.5]
    for unit in paste.units:
        if not later:
            judgements.append(judged(unit, Outcome.IGNORED, "nothing happened in the session "
                                     "after the paste", "", JudgedBy.RULE))
            continue
        rule = rule_outcome(unit, later)
        if rule is not None:
            judgements.append(judged(unit, rule.outcome, rule.reason, rule.evidence,
                                     JudgedBy.RULE))
        else:
            asked.append((f"U{len(asked) + 1}", unit))
    if not asked:
        return judgements
    stdin = judge_input(paste, asked, after)
    out = _cached_call(cache_dir, stdin, JUDGE_PROMPT, stdin, JUDGE_SCHEMA, usage, lock)
    answers = {str(answer["unit"]).strip("[] "): answer for answer in out["units"]}
    for label, unit in asked:
        answer = answers.get(label)
        if answer is None:
            raise LlmCallError(f"the model left out {label}")
        evidence = by_ref.get(str(answer["evidence"]).strip("[] "), "")
        judgements.append(judged(unit, Outcome(answer["outcome"]), answer["reason"], evidence,
                                 JudgedBy.MODEL))
    return judgements


def judge_session(session_id: str, shadow_log: Path, run: JudgeRun,
                  projects_root: Path = PROJECTS_ROOT, index_path: Path = SHADOW_INDEX_PATH,
                  cache_dir: Path = OUTCOME_CACHE) -> None:
    """Judge every paste of one session into run, at most JUDGE_CONCURRENCY model calls at
    a time."""
    pastes = session_pastes(shadow_log, session_id, index_path)
    if not pastes:
        return
    run.sessions += 1
    lock = threading.Lock()
    digests: dict[tuple[str, str | None], list[DigestLine] | None] = {}
    for paste in pastes:
        key = (paste.session_id, paste.agent_id)
        if key not in digests:
            transcript = transcript_for(paste.session_id, paste.agent_id, projects_root)
            digests[key] = (digest_lines(transcript, paste.agent_id is not None)
                            if transcript else None)

    def work(paste: PasteRecord) -> None:
        for doc_id in paste.legacy_documents:
            with lock:
                run.skipped.append(f"{paste.paste_id} {doc_id}: which summary items were "
                                   "pasted was not logged")
        if not paste.units:
            return
        lines = digests[(paste.session_id, paste.agent_id)]
        if lines is None:
            with lock:
                run.skipped.append(f"{paste.paste_id}: transcript not found")
            return
        try:
            judgements = judge_paste(paste, slice_after(lines, paste.ts), run.usage, lock,
                                     cache_dir)
        except LlmCallError as error:
            with lock:
                run.failures.append(f"{paste.paste_id}: {str(error)[:300]}")
            return
        with lock:
            run.pastes += 1
            run.units += len(judgements)
            run.judgements += judgements
            run.by_rule += sum(1 for j in judgements if j.judged_by is JudgedBy.RULE)
            run.outcomes.update(j.outcome.value for j in judgements)

    with ThreadPoolExecutor(max_workers=JUDGE_CONCURRENCY) as pool:
        list(pool.map(work, pastes))


def judge_and_record(session_ids: list[str], shadow_log: Path,
                     store: Path = USEFULNESS_PATH, projects_root: Path = PROJECTS_ROOT,
                     index_path: Path = SHADOW_INDEX_PATH, cache_dir: Path = OUTCOME_CACHE,
                     reason: str = "") -> JudgeRun:
    """Judge the pastes of the given sessions, store the judgements and log the run."""
    started = time.perf_counter()
    run = JudgeRun()
    for session_id in session_ids:
        judge_session(session_id, shadow_log, run, projects_root, index_path, cache_dir)
    record_judgements(store, run.judgements)
    run.seconds = round(time.perf_counter() - started, 2)
    log_activity(Activity.OUTCOMES_JUDGED, reason=reason,
                 session_id=session_ids[0] if len(session_ids) == 1 else None,
                 sessions=run.sessions, pastes=run.pastes, units=run.units,
                 used=run.outcomes[Outcome.USED.value],
                 ignored=run.outcomes[Outcome.IGNORED.value],
                 contradicted=run.outcomes[Outcome.CONTRADICTED.value], by_rule=run.by_rule,
                 model_calls=run.usage.calls, cached=run.usage.cached,
                 cost_usd=round(run.usage.cost_usd, 4), skipped=len(run.skipped),
                 failures=run.failures[:10], seconds=run.seconds)
    return run


def sessions_with_pastes(shadow_log: Path) -> list[str]:
    return list(dict.fromkeys(r["session_id"] for r in read_jsonl(shadow_log)
                              if r.get("injected")))


def render_run(run: JudgeRun) -> str:
    lines = [(f"judged {run.units} pasted units in {run.pastes} pastes over {run.sessions} "
              f"sessions: {run.outcomes['used']} used, {run.outcomes['ignored']} ignored, "
              f"{run.outcomes['contradicted']} contradicted ({run.by_rule} by rule); "
              f"model calls {run.usage.calls}, cached {run.usage.cached}, "
              f"cost ${run.usage.cost_usd:.4f}, {run.seconds} s")]
    for judgement in sorted(run.judgements, key=lambda j: (j.paste_ts, j.unit_id)):
        lines.append(f"  {judgement.paste_ts}  {judgement.session_id[:8]}  "
                     f"{judgement.outcome.value:12} {judgement.unit_id}")
        lines.append(f"      {judgement.reason} ({judgement.judged_by.value}"
                     + (f", evidence {judgement.evidence_uuid}" if judgement.evidence_uuid
                        else "") + ")")
    lines += [f"  skipped {s}" for s in run.skipped]
    lines += [f"  FAILED {f}" for f in run.failures]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from ccmem.hook import SHADOW_LOG

    parser = argparse.ArgumentParser(prog="ccmem.outcomes", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("session", help="judge the pastes of one session")
    one.add_argument("transcript", type=Path)
    commands.add_parser("all", help="judge the pastes of every session that has any")
    args = parser.parse_args(argv)
    if args.command == "session":
        sessions, reason = [args.transcript.stem], "by hand"
    else:
        sessions, reason = sessions_with_pastes(SHADOW_LOG), "every session, by hand"
    run = judge_and_record(sessions, SHADOW_LOG, reason=reason)
    print(render_run(run))
    return 1 if run.failures else 0


if __name__ == "__main__":
    sys.exit(main())
