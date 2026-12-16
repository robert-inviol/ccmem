"""How often the user repeats a correction already given in an earlier session.

1. Every correction item in the stored episodes, timed by the transcript record it cites.
2. Candidate repeats: a correction whose meaning vector (bge-small) is close to an earlier
   correction from another session. Haiku confirms each pair states the same rule; answers
   are cached, so a run pays only for new pairs.
3. A correction is a repeat when Haiku confirms at least one earlier pair.

count_repeats writes every correction and whether it repeats to REPEATS_PATH, which
`ccm usage` reads for its weekly counts. The ccm-repeats timer runs it once a day:

    .venv/bin/python -m ccmem.repeats
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from ccmem.activity import LOCAL_ZONE, Activity, log_activity
from ccmem.episodes_store import EPISODES_DIR
from ccmem.paths import DATA_DIR

REPEATS_PATH = DATA_DIR / "repeats.json"
SAME_RULE_CACHE = DATA_DIR / "cache" / "same_rule"
SIMILARITY_FLOOR = 0.75
"""Cosine similarity at which two corrections go to Haiku as a candidate pair."""
CANDIDATES_PER_CORRECTION = 5
CONFIRM_CONCURRENCY = 6
SAME_RULE_PROMPT = (
    "Two corrections a user gave a coding assistant in different sessions are on stdin. "
    "Answer same_rule true when following the first would have made the second "
    "unnecessary: they state the same rule or preference, even in different words. Answer "
    "false when they are only about the same topic."
)
SAME_RULE_SCHEMA = {
    "type": "object",
    "properties": {"same_rule": {"type": "boolean"}},
    "required": ["same_rule"],
    "additionalProperties": False,
}


@dataclass
class Correction:
    session_id: str
    transcript: str
    text: str
    record_uuid: str
    timestamp: str


@dataclass(frozen=True)
class CandidatePair:
    earlier: int
    later: int
    similarity: float


@dataclass
class RepeatRun:
    corrections: int = 0
    repeats: int = 0
    pairs_checked: int = 0
    calls: int = 0
    cost_usd: float = 0.0
    failures: list[str] = field(default_factory=list)


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def transcript_records(path: str) -> list[dict]:
    records = []
    with open(path, errors="replace") as handle:
        for line in handle:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def load_corrections(episodes_dir: Path) -> tuple[list[Correction], dict[str, str]]:
    """Corrections timed by their first cited record, oldest first, and each session's
    start time. A correction whose transcript is gone or lacks the record is left out."""
    corrections: list[Correction] = []
    session_started: dict[str, str] = {}
    for path in sorted(episodes_dir.glob("*.json")):
        stored = json.loads(path.read_text())
        if not stored["episodes"]:
            continue
        session_started[stored["session_id"]] = min(e["started"] for e in stored["episodes"])
        wanted = [item for episode in stored["episodes"] for item in episode["items"]
                  if item["kind"] == "correction" and item["record_uuids"]]
        if not wanted or not Path(stored["transcript"]).is_file():
            continue
        times = {r.get("uuid"): r.get("timestamp")
                 for r in transcript_records(stored["transcript"])}
        for item in wanted:
            uuid = item["record_uuids"][0]
            if times.get(uuid):
                corrections.append(Correction(stored["session_id"], stored["transcript"],
                                              item["text"], uuid, times[uuid]))
    corrections.sort(key=lambda c: c.timestamp)
    return corrections, session_started


def candidate_pairs(corrections: list[Correction]) -> list[CandidatePair]:
    """Earlier corrections from other sessions close in meaning to each correction, on
    the CPU in full precision."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    if not corrections:
        return []
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    vectors = np.asarray(model.encode([c.text for c in corrections], normalize_embeddings=True,
                                      batch_size=64, show_progress_bar=False))
    similarity = vectors @ vectors.T
    pairs = []
    for later in range(len(corrections)):
        scores = similarity[later, :later]
        for earlier in np.argsort(-scores)[:CANDIDATES_PER_CORRECTION]:
            if scores[earlier] < SIMILARITY_FLOOR:
                break
            if corrections[earlier].session_id != corrections[later].session_id:
                pairs.append(CandidatePair(int(earlier), later, float(scores[earlier])))
    return pairs


def confirm_pairs(corrections: list[Correction], pairs: list[CandidatePair], run: RepeatRun,
                  workers: int = CONFIRM_CONCURRENCY) -> list[CandidatePair]:
    """The pairs Haiku says state the same rule. A pair whose call fails is left
    unconfirmed and named in run.failures."""
    from ccmem import llm
    from ccmem.redact import redact_text

    usage, lock = llm.Usage(), threading.Lock()

    def same_rule(pair: CandidatePair) -> bool:
        text = (f"First: {redact_text(corrections[pair.earlier].text).text}\n"
                f"Second: {redact_text(corrections[pair.later].text).text}")
        try:
            return bool(llm._cached_call(SAME_RULE_CACHE, text, SAME_RULE_PROMPT, text,
                                         SAME_RULE_SCHEMA, usage, lock)["same_rule"])
        except llm.LlmCallError as error:
            with lock:
                run.failures.append(f"pair {pair.earlier}-{pair.later}: {str(error)[:120]}")
            return False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        verdicts = list(pool.map(same_rule, pairs))
    run.pairs_checked, run.calls, run.cost_usd = len(pairs), usage.calls, usage.cost_usd
    return [pair for pair, same in zip(pairs, verdicts) if same]


def count_repeats(episodes_dir: Path | None = None, out: Path | None = None,
                  reason: str = "by hand") -> RepeatRun:
    """Mark every stored correction as a repeat or not, write them to out and log the run.
    Places default to the module's, read at call time."""
    episodes_dir = episodes_dir or EPISODES_DIR
    out = out or REPEATS_PATH
    started = time.perf_counter()
    run = RepeatRun()
    corrections, _ = load_corrections(episodes_dir)
    confirmed = confirm_pairs(corrections, candidate_pairs(corrections), run)
    earlier_sessions: dict[int, set[str]] = defaultdict(set)
    for pair in confirmed:
        earlier_sessions[pair.later].add(corrections[pair.earlier].session_id)
    records = [{**asdict(c), "repeats": sorted(earlier_sessions.get(n, set()))}
               for n, c in enumerate(corrections)]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"corrections": records}, indent=1))
    tmp.replace(out)
    run.corrections, run.repeats = len(corrections), len(earlier_sessions)
    log_activity(Activity.REPEATS_COUNTED, reason=reason, corrections=run.corrections,
                 repeats=run.repeats, pairs=run.pairs_checked, calls=run.calls,
                 cost_usd=round(run.cost_usd, 4), failures=run.failures,
                 seconds=round(time.perf_counter() - started, 1))
    return run


@dataclass(frozen=True)
class WeekCount:
    week_start: date
    corrections: int
    repeats: int


def week_start(day: date) -> date:
    return day - timedelta(days=day.weekday())


def weekly_counts(path: Path | None = None, weeks: int = 6,
                  today: date | None = None) -> list[WeekCount]:
    """Corrections and repeats per week (Monday to Sunday, New Zealand time), the last
    `weeks` weeks oldest first; [] when nothing has been counted yet."""
    path = path or REPEATS_PATH
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = json.loads(path.read_text())["corrections"]
    this_week = week_start(today or datetime.now(LOCAL_ZONE).date())
    starts = [this_week - timedelta(weeks=n) for n in range(weeks - 1, -1, -1)]
    corrections = dict.fromkeys(starts, 0)
    repeats = dict.fromkeys(starts, 0)
    for record in records:
        start = week_start(parse_time(record["timestamp"]).astimezone(LOCAL_ZONE).date())
        if start in corrections:
            corrections[start] += 1
            repeats[start] += bool(record["repeats"])
    return [WeekCount(s, corrections[s], repeats[s]) for s in starts]


def main() -> int:
    """Count once; non-zero when a pair could not be checked."""
    return 1 if count_repeats(reason="daily count").failures else 0


if __name__ == "__main__":
    sys.exit(main())
