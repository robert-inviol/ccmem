"""Read and rate the shadow-mode recall log written by ccmem.hook.

    .venv/bin/python -m ccmem.shadow stats
    .venv/bin/python -m ccmem.shadow review [-n 20]
    .venv/bin/python -m ccmem.shadow rate <id>[.<hit>] useful|noise|stale

An entry would inject when at least one of its hits is new this session. `review` lists
those entries newest first, numbering each new hit; `rate` takes an entry id (rating all
its new hits) or `<id>.<hit>` for one hit, and appends to STATE_DIR/ratings.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from ccmem.hook import SESSIONS_DIR, SHADOW_LOG, append_jsonl, local_now
from ccmem.paths import STATE_DIR

RATINGS_LOG = STATE_DIR / "ratings.jsonl"
TOP_NOTES = 15
CUE_PREVIEW_CHARS = 160


class Rating(StrEnum):
    USEFUL = "useful"
    NOISE = "noise"
    STALE = "stale"


class UnknownEntryError(LookupError):
    pass


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def new_hits(entry: dict[str, Any]) -> list[dict[str, Any]]:
    return [hit for hit in entry["hits"] if hit["new_this_session"]]


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(fraction * len(ordered))) - 1]


def folder_name(folder: str) -> str:
    return folder.removesuffix("/memory")


# ----------------------------------------------------------------------------- stats


def event_counts(sessions_dir: Path) -> Counter[str]:
    """Searched events per hook event name, over every session state file."""
    counts: Counter[str] = Counter()
    for path in sessions_dir.glob("*.json"):
        counts.update(json.loads(path.read_text())["events"])
    return counts


def stats_text(entries: list[dict[str, Any]], counts: Counter[str],
               ratings: list[dict[str, Any]]) -> str:
    lines = [f"shadow log: {len(entries)} entries"]
    lines.append("")
    lines.append(f"{'event':<18} {'events':>7} {'logged':>7} {'inject':>7} {'inject%':>8} "
                 f"{'p50 ms':>7} {'p95 ms':>7}")
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_event[entry["event"]].append(entry)
    for event in sorted(set(counts) | set(by_event)):
        logged = by_event.get(event, [])
        injecting = [e for e in logged if new_hits(e)]
        total = counts.get(event, 0)
        rate = f"{100 * len(injecting) / total:.1f}" if total else "-"
        latencies = [e["latency_ms"] for e in logged]
        p50 = f"{percentile(latencies, 0.5):.0f}" if latencies else "-"
        p95 = f"{percentile(latencies, 0.95):.0f}" if latencies else "-"
        lines.append(f"{event:<18} {total:>7} {len(logged):>7} {len(injecting):>7} "
                     f"{rate:>8} {p50:>7} {p95:>7}")
    lines.append("")
    lines.append("events: hook calls counted in session state; logged: calls with any hit; "
                 "inject: calls with a hit new this session; latency is in-process, logged calls")

    note_counts: Counter[str] = Counter()
    folder_counts: Counter[str] = Counter()
    entity_counts: Counter[str] = Counter()
    for entry in entries:
        for hit in new_hits(entry):
            note_counts[hit["note_id"]] += 1
            folder_counts[folder_name(hit["folder"])] += 1
            entity_counts["entity" if hit["entity_hits"] else "bm25 only"] += 1
    lines += ["", f"top notes (would-inject count, top {TOP_NOTES})"]
    lines += [f"{count:>6}  {note_id}" for note_id, count in note_counts.most_common(TOP_NOTES)]
    lines += ["", "per folder (would-inject hits)"]
    lines += [f"{count:>6}  {folder}" for folder, count in folder_counts.most_common()]
    lines += ["", "would-inject hits by match"]
    lines += [f"{count:>6}  {kind}" for kind, count in entity_counts.most_common()]
    rating_counts = Counter(r["rating"] for r in ratings)
    lines += ["", f"ratings: {len(ratings)} hits rated"]
    lines += [f"{count:>6}  {rating}" for rating, count in rating_counts.most_common()]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- review


def review_text(entries: list[dict[str, Any]], limit: int,
                ratings: list[dict[str, Any]]) -> str:
    rated = {(r["entry_id"], r["hit"]): r["rating"] for r in ratings}
    injecting = [e for e in entries if new_hits(e)][-limit:]
    blocks = []
    for entry in reversed(injecting):
        cue = " | ".join(line for line in entry["cue"].splitlines() if line)
        header = (f"[{entry['id']}] {entry['ts']} {entry['event']}"
                  f"{' ' + entry['tool_name'] if entry.get('tool_name') else ''}"
                  f"{' agent ' + entry['agent_id'] if entry.get('agent_id') else ''}"
                  f"  cwd {entry['cwd']}")
        lines = [header, f"  cue: {cue[:CUE_PREVIEW_CHARS]}"]
        for number, hit in enumerate(new_hits(entry), start=1):
            match = ", ".join(hit["entity_hits"]) or "bm25"
            rating = rated.get((entry["id"], number))
            lines.append(f"  {entry['id']}.{number}  {hit['note_id']}  "
                         f"score {hit['score']}  ({match})"
                         f"{'  rated ' + rating if rating else ''}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "no would-inject entries"


# ------------------------------------------------------------------------------ rate


@dataclass(frozen=True)
class RatingTarget:
    entry_id: str
    hit: int | None


def parse_target(text: str) -> RatingTarget:
    entry_id, _, hit = text.partition(".")
    return RatingTarget(entry_id, int(hit) if hit else None)


def rating_records(entries: list[dict[str, Any]], target: RatingTarget,
                   rating: Rating) -> list[dict[str, Any]]:
    entry = next((e for e in entries if e["id"] == target.entry_id), None)
    if entry is None:
        raise UnknownEntryError(f"no shadow log entry {target.entry_id}")
    hits = new_hits(entry)
    numbers = [target.hit] if target.hit is not None else list(range(1, len(hits) + 1))
    records = []
    for number in numbers:
        if not 1 <= number <= len(hits):
            raise UnknownEntryError(f"entry {target.entry_id} has no new hit {number}")
        records.append({
            "ts": local_now(),
            "entry_id": target.entry_id,
            "hit": number,
            "note_id": hits[number - 1]["note_id"],
            "session_id": entry["session_id"],
            "event": entry["event"],
            "rating": rating.value,
        })
    return records


# ------------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ccmem.shadow", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stats", help="events, hit rate, latency, top notes, per folder")
    review = commands.add_parser("review", help="most recent would-inject entries")
    review.add_argument("-n", type=int, default=20)
    rate = commands.add_parser("rate", help="rate an entry's new hits, or one hit")
    rate.add_argument("target", help="<id> or <id>.<hit>")
    rate.add_argument("rating", choices=[r.value for r in Rating])
    args = parser.parse_args(argv)

    entries = read_jsonl(SHADOW_LOG)
    ratings = read_jsonl(RATINGS_LOG)
    match args.command:
        case "stats":
            print(stats_text(entries, event_counts(SESSIONS_DIR), ratings))
        case "review":
            print(review_text(entries, args.n, ratings))
        case "rate":
            records = rating_records(entries, parse_target(args.target), Rating(args.rating))
            for record in records:
                append_jsonl(RATINGS_LOG, record)
                print(f"{record['entry_id']}.{record['hit']} {record['note_id']}: "
                      f"{record['rating']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
