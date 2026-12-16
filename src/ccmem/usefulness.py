"""The usefulness record: what became of each memory unit after it was pasted.

A unit is what the hook pastes whole: a memory note's card ("<note id>") or one item of a
session summary ("episodes/<session id>#item:<item key>"). After a session ends or compacts,
ccmem.outcomes judges each unit pasted into it as used, ignored or contradicted, and the
judgements are stored here, one row per paste and unit, in a SQLite file next to the
indexes. Rows are never deleted: a contradicted unit stays, marked disputed, and every
later paste of it says so. The one exception is the memory check (ccmem.dedupe): when it
finds two notes that disagree it stores a contradicted row for each, judged by CHECK, and
removes those rows once a later check of the changed pair finds no disagreement. Check rows
mark the unit disputed but do not count toward its usefulness.

A unit's usefulness is a smoothed rate. Each session that judged the unit contributes at
most one paste's worth of evidence, split by the share of its pastes that were used,
ignored or contradicted, so one long session cannot dominate. Ignored evidence counts
IGNORED_WEIGHT, contradicted CONTRADICTED_WEIGHT, used 1; PRIOR_USED and PRIOR_NOT_USED
make a unit with no evidence exactly neutral (0.5).

This module loads only the standard library, so the hook can read it.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from ccmem.local_zone import LOCAL_ZONE

from ccmem.episodes_store import EPISODES_DIR
from ccmem.meaning import item_key
from ccmem.paths import DATA_DIR

USEFULNESS_PATH = Path(os.environ.get("CCM_USEFULNESS", DATA_DIR / "usefulness.sqlite"))
PRIOR_USED = 1.0
PRIOR_NOT_USED = 1.0
IGNORED_WEIGHT = 0.5
CONTRADICTED_WEIGHT = 2.0
RATE_LIMIT = 0.02
"""A rate is kept within [RATE_LIMIT, 1 - RATE_LIMIT] before it becomes log-odds."""
QUERY_BATCH = 400

SCHEMA = """
CREATE TABLE IF NOT EXISTS judgement (
    paste_id TEXT NOT NULL,
    unit_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    paste_ts TEXT NOT NULL,
    outcome TEXT NOT NULL,
    reason TEXT NOT NULL,
    evidence_uuid TEXT NOT NULL,
    judged_by TEXT NOT NULL,
    judged_at TEXT NOT NULL,
    PRIMARY KEY (paste_id, unit_id)
);
CREATE INDEX IF NOT EXISTS judgement_unit ON judgement (unit_id);
CREATE INDEX IF NOT EXISTS judgement_session ON judgement (session_id);
"""


class Outcome(StrEnum):
    USED = "used"
    IGNORED = "ignored"
    CONTRADICTED = "contradicted"


class JudgedBy(StrEnum):
    RULE = "rule"
    """A deterministic signal in the transcript, such as a Read of the note."""
    MODEL = "model"
    CHECK = "check"
    """The memory check found the note disagrees with another note; not a paste outcome."""


@dataclass(frozen=True)
class Judgement:
    paste_id: str
    """The shadow-log record id of the paste."""
    unit_id: str
    session_id: str
    paste_ts: str
    outcome: Outcome
    reason: str
    evidence_uuid: str
    """The transcript record the judgement rests on; empty when there is none."""
    judged_by: JudgedBy
    judged_at: str


@dataclass(frozen=True)
class Dispute:
    """The latest judgement that found a unit wrong."""

    day: str
    reason: str
    session_id: str
    by_check: bool = False
    """Found by the memory check comparing two notes rather than by a session."""

    def line(self) -> str:
        """Like `Disputed: on 29 Nov a session found the PR merged (session 0f81131f).` or,
        from the memory check, `Disputed: on 29 Nov the memory check found it disagrees with
        x.md: ...`."""
        reason = self.reason.strip().rstrip(".")
        if self.by_check:
            return f"Disputed: on {self.day} the memory check found {reason}."
        return f"Disputed: on {self.day} a session found {reason} (session {self.session_id[:8]})."


@dataclass(frozen=True)
class Usefulness:
    rate: float
    pasted: int
    used: int
    ignored: int
    contradicted: int
    dispute: Dispute | None = None
    ignored_streak: int = 0
    """How many of the latest sessions that judged the unit, in a row, only ignored it."""

    @property
    def log_odds(self) -> float:
        rate = min(1 - RATE_LIMIT, max(RATE_LIMIT, self.rate))
        return math.log(rate / (1 - rate))


NEUTRAL = Usefulness(rate=PRIOR_USED / (PRIOR_USED + PRIOR_NOT_USED), pasted=0, used=0,
                     ignored=0, contradicted=0)


def open_store(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def record_judgements(path: Path, judgements: Iterable[Judgement]) -> int:
    """Store judgements, replacing an earlier judgement of the same paste and unit (a
    session judged at compaction is judged again, with more transcript, when it ends)."""
    rows = [(j.paste_id, j.unit_id, j.session_id, j.paste_ts, j.outcome.value, j.reason,
             j.evidence_uuid, j.judged_by.value, j.judged_at) for j in judgements]
    db = open_store(path)
    try:
        db.executemany("INSERT OR REPLACE INTO judgement VALUES (?,?,?,?,?,?,?,?,?)", rows)
        db.commit()
    finally:
        db.close()
    return len(rows)


def remove_judgements(path: Path, paste_id: str) -> int:
    """Delete the rows of one paste id; returns how many. Only the memory check uses it, for
    its own rows."""
    if not path.is_file():
        return 0
    db = open_store(path)
    try:
        removed = db.execute("DELETE FROM judgement WHERE paste_id = ?", (paste_id,)).rowcount
        db.commit()
    finally:
        db.close()
    return removed


def _row_judgement(row: Sequence[str]) -> Judgement:
    return Judgement(paste_id=row[0], unit_id=row[1], session_id=row[2], paste_ts=row[3],
                     outcome=Outcome(row[4]), reason=row[5], evidence_uuid=row[6],
                     judged_by=JudgedBy(row[7]), judged_at=row[8])


def read_judgements(path: Path, unit_ids: Iterable[str] | None = None,
                    session_id: str | None = None) -> list[Judgement]:
    """Judgements of the given units, or of one session, or all; a missing store reads as
    empty."""
    if not path.is_file():
        return []
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        if unit_ids is not None:
            wanted = list(dict.fromkeys(unit_ids))
            rows: list[Sequence[str]] = []
            for start in range(0, len(wanted), QUERY_BATCH):
                part = wanted[start:start + QUERY_BATCH]
                rows += db.execute(
                    f"SELECT * FROM judgement WHERE unit_id IN ({','.join('?' * len(part))})",
                    part).fetchall()
        elif session_id is not None:
            rows = db.execute("SELECT * FROM judgement WHERE session_id = ?",
                              (session_id,)).fetchall()
        else:
            rows = db.execute("SELECT * FROM judgement").fetchall()
    finally:
        db.close()
    return [_row_judgement(row) for row in rows]


def short_day(ts: str) -> str:
    """Like "29 Nov" in New Zealand time."""
    moment = datetime.fromisoformat(ts)
    if moment.tzinfo is not None:
        moment = moment.astimezone(LOCAL_ZONE)
    return f"{moment.day} {moment:%b}"


def usefulness(judgements: Sequence[Judgement]) -> Usefulness:
    """The smoothed usefulness of one unit from its judgements. Memory-check rows only mark
    the unit disputed."""
    if not judgements:
        return NEUTRAL
    disputes = sorted((j for j in judgements if j.outcome is Outcome.CONTRADICTED),
                      key=lambda j: j.paste_ts)
    dispute = (Dispute(day=short_day(disputes[-1].paste_ts), reason=disputes[-1].reason,
                       session_id=disputes[-1].session_id,
                       by_check=disputes[-1].judged_by is JudgedBy.CHECK)
               if disputes else None)
    judgements = [j for j in judgements if j.judged_by is not JudgedBy.CHECK]
    if not judgements:
        return replace(NEUTRAL, dispute=dispute)
    by_session: dict[str, list[Judgement]] = defaultdict(list)
    for judgement in judgements:
        by_session[judgement.session_id].append(judgement)
    used = ignored = contradicted = 0.0
    for session in by_session.values():
        share = 1.0 / len(session)
        used += share * sum(1 for j in session if j.outcome is Outcome.USED)
        ignored += share * sum(1 for j in session if j.outcome is Outcome.IGNORED)
        contradicted += share * sum(1 for j in session if j.outcome is Outcome.CONTRADICTED)
    rate = (PRIOR_USED + used) / (PRIOR_USED + PRIOR_NOT_USED + used
                                  + IGNORED_WEIGHT * ignored
                                  + CONTRADICTED_WEIGHT * contradicted)
    latest_first = sorted(by_session.values(),
                          key=lambda session: max(j.paste_ts for j in session), reverse=True)
    streak = 0
    for session in latest_first:
        if any(j.outcome is not Outcome.IGNORED for j in session):
            break
        streak += 1
    return Usefulness(
        rate=rate, pasted=len(judgements),
        used=sum(1 for j in judgements if j.outcome is Outcome.USED),
        ignored=sum(1 for j in judgements if j.outcome is Outcome.IGNORED),
        contradicted=sum(1 for j in judgements if j.outcome is Outcome.CONTRADICTED),
        dispute=dispute, ignored_streak=streak)


def usefulness_of(path: Path, unit_ids: Iterable[str]) -> dict[str, Usefulness]:
    """Usefulness of each unit that has judgements; units without any are left out."""
    grouped: dict[str, list[Judgement]] = defaultdict(list)
    for judgement in read_judgements(path, unit_ids=unit_ids):
        grouped[judgement.unit_id].append(judgement)
    return {unit_id: usefulness(found) for unit_id, found in grouped.items()}


@dataclass(frozen=True)
class UnitRecord:
    unit_id: str
    usefulness: Usefulness


@dataclass(frozen=True)
class Totals:
    pasted: int
    used: int
    ignored: int
    contradicted: int
    units: int
    sessions: int
    most_ignored: list[UnitRecord]
    disputed: list[UnitRecord]


def totals(path: Path, listed: int = 5) -> Totals:
    """Counts over every paste judgement, the units ignored most often and every disputed
    unit, memory-check disputes included."""
    everything = read_judgements(path)
    grouped: dict[str, list[Judgement]] = defaultdict(list)
    for judgement in everything:
        grouped[judgement.unit_id].append(judgement)
    judgements = [j for j in everything if j.judged_by is not JudgedBy.CHECK]
    records = [UnitRecord(unit_id, usefulness(found)) for unit_id, found in grouped.items()]
    ignored = sorted((r for r in records if r.usefulness.ignored),
                     key=lambda r: (-r.usefulness.ignored, r.usefulness.rate, r.unit_id))
    disputed = sorted((r for r in records if r.usefulness.dispute is not None),
                      key=lambda r: r.unit_id)
    return Totals(
        pasted=len(judgements),
        used=sum(1 for j in judgements if j.outcome is Outcome.USED),
        ignored=sum(1 for j in judgements if j.outcome is Outcome.IGNORED),
        contradicted=sum(1 for j in judgements if j.outcome is Outcome.CONTRADICTED),
        units=len({j.unit_id for j in judgements}),
        sessions=len({j.session_id for j in judgements}),
        most_ignored=ignored[:listed], disputed=disputed)


def stored_item_line(kind: str, text: str) -> str:
    """A stored episode item as its line in the summary document: continuation lines are
    joined with a space, as the hook reads them."""
    lines = [line.strip() for line in text.splitlines() if line.strip()] or [""]
    return f"- {kind.replace('_', ' ')}: {' '.join(lines)}"


def describe_unit(unit_id: str, episodes_dir: Path = EPISODES_DIR, chars: int = 90,
                  with_title: bool = True) -> str:
    """A unit in a few words: a note's file name, or the start of a summary item's text,
    after its session's title with with_title."""
    session_id, mark, key = unit_id.partition("#item:")
    if not mark:
        return Path(unit_id).name
    session_id = session_id.removeprefix("episodes/")
    path = episodes_dir / f"{session_id}.json"
    if path.is_file():
        for episode in json.loads(path.read_text(encoding="utf-8")).get("episodes", []):
            for item in episode.get("items", []):
                line = stored_item_line(item["kind"], item["text"])
                if item_key(line) == key:
                    text = line[2:]
                    text = text if len(text) <= chars else text[:chars].rstrip() + "..."
                    return f'"{episode["title"]}" {text}' if with_title else text
    return f"item {key} of session {session_id[:8]}"
