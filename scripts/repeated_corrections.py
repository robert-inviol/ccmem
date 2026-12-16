"""How often the user repeats a correction across sessions, and how many repeats recall would
have caught.

    .venv/bin/python scripts/repeated_corrections.py --out data/results/repeats.json

1. The repeats ccmem.repeats finds: corrections that Haiku confirms state the same rule
   as an earlier correction from another session.
2. For each confirmed repeat, the cue the hook would have had just before the later
   correction (last typed prompt and last five tool calls) is searched in the notes index,
   counting only documents from sessions that started before that moment. A repeat is
   caught when a document from a session that already held the rule passes the gate.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ccmem.episodes_store import EPISODES_DIR, session_id_of_document
from ccmem.hook import tool_event_line
from ccmem.lexical import LexicalHit, LexicalIndex, cue_text, lexical_search, query_terms
from ccmem.paths import SHADOW_INDEX_PATH
from ccmem.prompts import human_text
from ccmem.redact import redact_text
from ccmem.repeats import (Correction, RepeatRun, candidate_pairs, confirm_pairs,
                           load_corrections, parse_time, transcript_records)
from ccmem.tool_events import TOOL_EVENTS_IN_CUE
from ccmem.types import Cue, Representation


TOP_K = 3


def passes_injection_gate(hit: LexicalHit, terms: int) -> bool:
    """The keyword-and-name gate this replay measures, as the hook applied it before it
    scored units by probability: a strong name match, or a BM25 score of at least 2.0 per
    query term on a cue of at least 5 terms."""
    return hit.strong_tier or (terms >= 5 and hit.bm25 / terms >= 2.0)


def cue_before(correction: Correction) -> Cue:
    """The hook's cue just before the correction's record: the last typed prompt before it
    and the last five tool calls."""
    prompt = ""
    tool_events: list[str] = []
    for record in transcript_records(correction.transcript):
        if record.get("uuid") == correction.record_uuid:
            break
        if record.get("isSidechain") or record.get("isMeta") or record.get("isCompactSummary"):
            continue
        content = record.get("message", {}).get("content")
        if record.get("type") == "user" and isinstance(content, str):
            human = human_text(content)
            if human:
                prompt = redact_text(human).text
        elif record.get("type") == "assistant" and isinstance(content, list):
            for block in content:
                if block.get("type") == "tool_use":
                    tool_input = block.get("input") if isinstance(block.get("input"), dict) else {}
                    tool_events.append(tool_event_line(str(block.get("name")), tool_input))
                    del tool_events[:-TOOL_EVENTS_IN_CUE]
    return Cue(prompt=prompt, tool_events=tool_events)


def caught(index: LexicalIndex, correction: Correction, holders: set[str],
           session_started: dict[str, str]) -> tuple[bool, list[str]]:
    """Whether a gated top hit, from a session that started before the correction, comes
    from a session that already held the rule; and the gated hits."""
    cue = cue_before(correction)
    if not cue.prompt and not cue.tool_events:
        return False, []
    terms = query_terms(cue_text(cue))
    moment = parse_time(correction.timestamp)
    gated = []
    for hit in lexical_search(index, cue, Representation.R1_BODY, TOP_K * 4):
        session = session_id_of_document(hit.note_id)
        if session is not None:
            started = session_started.get(session)
            if session == correction.session_id or not started or parse_time(started) >= moment:
                continue
        if passes_injection_gate(hit, terms):
            gated.append(hit.note_id)
        if len(gated) == TOP_K:
            break
    return any(session_id_of_document(n) in holders for n in gated), gated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    corrections, session_started = load_corrections(EPISODES_DIR)
    print(f"corrections: {len(corrections)} in {len({c.session_id for c in corrections})} sessions")
    run = RepeatRun()
    pairs = confirm_pairs(corrections, candidate_pairs(corrections), run, args.workers)
    print(f"same-rule checks: {run.pairs_checked}, calls {run.calls}, cost ${run.cost_usd:.2f}, "
          f"failed {len(run.failures)}")
    earlier_holders: dict[int, set[str]] = defaultdict(set)
    for pair in pairs:
        earlier_holders[pair.later].add(corrections[pair.earlier].session_id)
    index = LexicalIndex.open_read_only(SHADOW_INDEX_PATH)
    repeats = []
    for later, holders in sorted(earlier_holders.items()):
        hit, gated = caught(index, corrections[later], holders, session_started)
        repeats.append({"correction": corrections[later].text,
                        "session_id": corrections[later].session_id,
                        "timestamp": corrections[later].timestamp,
                        "earlier_sessions": sorted(holders),
                        "earlier_texts": [corrections[p.earlier].text for p in pairs if p.later == later],
                        "caught": hit, "gated_hits": gated})
    caught_count = sum(r["caught"] for r in repeats)
    summary = {"corrections": len(corrections), "repeats": len(repeats),
               "repeat_rate": round(len(repeats) / max(len(corrections), 1), 3),
               "caught": caught_count,
               "caught_rate": round(caught_count / max(len(repeats), 1), 3)}
    args.out.write_text(json.dumps({"summary": summary, "repeats": repeats}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
