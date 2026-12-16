"""Replay real session transcripts through the hook's injection gate, without a model.

    .venv/bin/python scripts/replay_injections.py --days 14 --out data/results/replay.jsonl

For each transcript, walks user prompts and tool calls in order, builds the same Q2 cue the
hook builds, and records every note the gate would inject (once per note per session,
skipping notes the session read itself). Notes created by the replayed session are
skipped, since the session could not have recalled what it had not written yet.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from ccmem.hook import notes_read_by_tool, tool_event_line
from ccmem.lexical import LexicalHit, LexicalIndex, cue_text, lexical_search, query_terms
from ccmem.paths import PROJECTS_ROOT, SHADOW_INDEX_PATH
from ccmem.prompts import human_text
from ccmem.redact import redact_text
from ccmem.tool_events import TOOL_EVENTS_IN_CUE
from ccmem.types import Cue, Representation


TOP_K = 3


def passes_injection_gate(hit: LexicalHit, terms: int) -> bool:
    """The keyword-and-name gate this replay measures, as the hook applied it before it
    scored units by probability: a strong name match, or a BM25 score of at least 2.0 per
    query term on a cue of at least 5 terms."""
    return hit.strong_tier or (terms >= 5 and hit.bm25 / terms >= 2.0)

INJECT_MAX_NOTES = 2


def notes_created_by_session(index: LexicalIndex) -> dict[str, str]:
    """note_id -> originSessionId from the note's frontmatter, where present."""
    created: dict[str, str] = {}
    for note_id, body in index.db.execute("SELECT id, body FROM note"):
        path = PROJECTS_ROOT / note_id
        if not path.is_file():
            continue
        head = path.read_text(errors="replace")[:1000]
        for line in head.splitlines():
            if line.strip().startswith("originSessionId:"):
                created[note_id] = line.split(":", 1)[1].strip()
    return created


def replay_transcript(path: Path, index: LexicalIndex, created: dict[str, str]) -> list[dict]:
    session_id = path.stem
    prompt = ""
    tool_events: list[str] = []
    read: set[str] = set()
    injected: set[str] = set()
    records: list[dict] = []
    for line in path.open(errors="replace"):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("isSidechain"):
            continue
        content = entry.get("message", {}).get("content")
        if entry.get("type") == "user" and isinstance(content, str):
            human = human_text(content)
            if not human:
                continue
            prompt = redact_text(human).text
            trigger = "UserPromptSubmit"
        elif entry.get("type") == "assistant" and isinstance(content, list):
            uses = [b for b in content if b.get("type") == "tool_use"]
            if not uses:
                continue
            for use in uses:
                tool_input = use.get("input") if isinstance(use.get("input"), dict) else {}
                tool_events.append(tool_event_line(use["name"], tool_input))
                del tool_events[:-TOOL_EVENTS_IN_CUE]
                read.update(notes_read_by_tool(use["name"], tool_input))
            trigger = "PostToolUse"
        else:
            continue
        cue = Cue(prompt=prompt, tool_events=list(tool_events))
        if not cue.prompt and not cue.tool_events:
            continue
        terms = query_terms(cue_text(cue))
        chosen = 0
        for hit in lexical_search(index, cue, Representation.R1_BODY, TOP_K):
            if chosen == INJECT_MAX_NOTES:
                break
            if hit.note_id in read or hit.note_id in injected:
                continue
            if created.get(hit.note_id) == session_id:
                continue
            if not passes_injection_gate(hit, terms):
                continue
            injected.add(hit.note_id)
            chosen += 1
            records.append({
                "session_id": session_id,
                "transcript": str(path),
                "ts": entry.get("timestamp"),
                "trigger": trigger,
                "note_id": hit.note_id,
                "strong_tier": hit.strong_tier,
                "entity_hits": list(hit.entity_hits),
                "prompt": prompt[:400],
                "tool_events": list(tool_events),
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=float, default=14)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-cwd-substring", default="ccmem")
    args = parser.parse_args()
    cutoff = time.time() - args.days * 86400
    index = LexicalIndex.open_read_only(SHADOW_INDEX_PATH)
    created = notes_created_by_session(index)
    transcripts = [p for p in PROJECTS_ROOT.glob("*/*.jsonl") if p.stat().st_mtime >= cutoff]
    sessions = 0
    with args.out.open("w") as out:
        for path in sorted(transcripts):
            head = path.read_text(errors="replace")[:20000]
            if args.exclude_cwd_substring in head:
                continue
            sessions += 1
            for record in replay_transcript(path, index, created):
                out.write(json.dumps(record) + "\n")
    print(f"replayed {sessions} sessions from {len(transcripts)} transcripts")


if __name__ == "__main__":
    random.seed(0)
    main()
