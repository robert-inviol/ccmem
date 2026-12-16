"""Which session-summary items restate a memory note.

A summary item that says what a memory note already says adds nothing to the note, and
pasting both repeats the lesson. Each lesson item (a decision, correction or dead end) is
checked once: Haiku sees it with the NEIGHBOURS notes nearest to it in meaning and names
the note it restates, or none. Answers are stored per item in the restatements store; the
recall hook skips an item that restates a note still on disk (ccmem.hook). Item and note
texts go through the redactor before the call. Each run is logged to the activity log as
`restatements_checked`, with every match.

Meaning closeness alone cannot decide this: an item restating a note in other words sits
further from it than an item stating a different fact about the same subject.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ccmem.activity import LOCAL_ZONE, Activity, log_activity
from ccmem.episodes_store import EPISODES_DIR
from ccmem.paths import DATA_DIR, PROJECTS_ROOT, VECTORS_PATH
from ccmem.relevance import ITEM_UNIT_MARK, UnitKind, item_unit_id
from ccmem.usefulness import stored_item_line

RESTATED_PATH = DATA_DIR / "restated.sqlite"
RESTATED_CACHE = DATA_DIR / "cache" / "restated"
LESSON_KINDS = frozenset({UnitKind.DECISION, UnitKind.CORRECTION, UnitKind.DEAD_END})
NEIGHBOURS = 3
ITEMS_PER_CALL = 8
CHECK_CONCURRENCY = 4
NOTE_CHARS = 1500
"""Note text shown to the model, after its name and description."""

PROMPT = (
    "You check whether lessons from a coding agent's past session summaries are already "
    "recorded in its memory notes. Stdin lists numbered items; under each are up to three "
    "memory notes, each headed 'Note file:' and its file name. For each item, set restates "
    "to exactly that file name (like feedback_x.md) of the note that already records the same rule, lesson, decision or fact: the item's "
    "core point is in the note, so an agent that read the note would act the same way. "
    "Small extras in the item (how output is laid out, one example, which session it came "
    "from) do not make it different. Answer an empty string when no note records the core "
    "point: when the item states a different fact, a different rule on a similar topic, "
    "or a step or value the note lacks that changes what the agent would do, or when it "
    "is about a different ticket, PR, repo, site, person or system. Judge only from the "
    "texts given. "
    "reason: at most 20 words."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item": {"type": "integer"},
                    "restates": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["item", "restates", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answers"],
    "additionalProperties": False,
}
STORE_SCHEMA = """
CREATE TABLE IF NOT EXISTS restated (
    unit_id TEXT PRIMARY KEY,
    note_id TEXT,
    reason TEXT NOT NULL,
    checked_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class LessonItem:
    unit_id: str
    text: str


@dataclass(frozen=True)
class Restatement:
    """An item and the note it restates."""

    unit_id: str
    item_text: str
    note_id: str
    reason: str


@dataclass
class CheckRun:
    checked: int = 0
    matches: list[Restatement] = field(default_factory=list)
    without_vectors: int = 0
    failures: list[str] = field(default_factory=list)
    calls: int = 0
    cached: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0


def open_store(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.executescript(STORE_SCHEMA)
    return db


def restated_notes(path: Path, unit_ids: Iterable[str]) -> dict[str, str]:
    """The note each given item restates, for the items found to restate one."""
    wanted = [unit_id for unit_id in unit_ids if ITEM_UNIT_MARK in unit_id]
    if not wanted or not path.is_file():
        return {}
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = db.execute(
            f"SELECT unit_id, note_id FROM restated WHERE note_id IS NOT NULL "
            f"AND unit_id IN ({','.join('?' * len(wanted))})", wanted).fetchall()
    finally:
        db.close()
    return dict(rows)


def checked_items(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    db = open_store(path)
    try:
        return {row[0] for row in db.execute("SELECT unit_id FROM restated")}
    finally:
        db.close()


def lesson_items(episodes_dir: Path) -> Iterator[LessonItem]:
    """Every decision, correction and dead-end item of the stored session summaries."""
    for path in sorted(episodes_dir.glob("*.json")):
        stored = json.loads(path.read_text(encoding="utf-8"))
        for episode in stored.get("episodes", []):
            for item in episode.get("items", []):
                kind = item["kind"].replace("_", " ")
                if kind in LESSON_KINDS:
                    line = stored_item_line(item["kind"], item["text"])
                    yield LessonItem(unit_id=item_unit_id(stored["session_id"], line),
                                     text=line[2:])


def nearest_notes(items: Sequence[LessonItem], vectors_path: Path
                  ) -> tuple[dict[str, list[str]], int]:
    """The NEIGHBOURS memory notes nearest in meaning to each item (by the closest of a
    note's head, card and mean-chunk vectors), and how many items have no vector yet."""
    import numpy as np

    from ccmem.near_copies import CHUNK_MEAN_MARGIN, ITEM_LABEL_PREFIX

    db = sqlite3.connect(f"file:{vectors_path}?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT unit_id, doc_id, label, vector FROM unit").fetchall()
    finally:
        db.close()
    item_vectors: dict[str, np.ndarray] = {}
    heads: dict[str, dict[str, np.ndarray]] = {}
    chunks: dict[str, list[np.ndarray]] = {}
    for _, doc_id, label, blob in rows:
        vector = np.frombuffer(blob, dtype=np.float32)
        if doc_id.startswith("episodes/"):
            if label.startswith(ITEM_LABEL_PREFIX):
                session = doc_id.split("/")[1]
                item_vectors[f"episodes/{session}{ITEM_UNIT_MARK}"
                             f"{label[len(ITEM_LABEL_PREFIX):]}"] = vector
        elif label in ("head", "card"):
            heads.setdefault(doc_id, {})[label] = vector
        elif label.startswith("chunk"):
            chunks.setdefault(doc_id, []).append(vector)
    notes = sorted(n for n in heads if "head" in heads[n])
    if not notes:
        return {}, len(items)
    head = np.array([heads[n]["head"] for n in notes])
    card = np.array([heads[n].get("card", heads[n]["head"]) for n in notes])
    means = []
    for note in notes:
        mean = np.mean(chunks[note], axis=0) if note in chunks else heads[note]["head"]
        means.append(mean / (np.linalg.norm(mean) or 1.0))
    chunk_mean = np.array(means)
    present = [item for item in items if item.unit_id in item_vectors]
    if not present:
        return {}, len(items)
    query = np.array([item_vectors[item.unit_id] for item in present])
    scores = np.maximum.reduce([query @ head.T, query @ card.T,
                                query @ chunk_mean.T - CHUNK_MEAN_MARGIN])
    nearest = {}
    for row, item in enumerate(present):
        order = np.argsort(-scores[row])[:NEIGHBOURS]
        nearest[item.unit_id] = [notes[i] for i in order]
    return nearest, len(items) - len(present)


def note_text(note_id: str, projects_root: Path) -> str | None:
    """A note as the model sees it: file name, description and the start of its body,
    redacted; None when the note is gone."""
    from ccmem.notes import parse_note_text
    from ccmem.redact import redact_text

    path = projects_root / note_id
    if not path.is_file():
        return None
    note = parse_note_text(path.read_text(encoding="utf-8"), note_id.rsplit("/", 1)[0], path)
    body = redact_text(note.body).text
    body = body if len(body) <= NOTE_CHARS else body[:NOTE_CHARS].rstrip() + "..."
    return f"{path.name}\nDescription: {redact_text(note.description).text}\n{body}"


def call_input(batch: Sequence[LessonItem], nearest: dict[str, list[str]],
               notes: dict[str, str]) -> str:
    from ccmem.redact import redact_text

    parts = []
    for number, item in enumerate(batch, 1):
        shown = "\n\n".join(f"Note file: {notes[n]}" for n in nearest[item.unit_id]
                              if n in notes)
        parts.append(f"Item {number}: {redact_text(item.text).text}\n\n{shown}")
    return "\n\n=====\n\n".join(parts)


@dataclass
class BatchAnswer:
    answered: list[tuple[LessonItem, str | None, str]]
    """Each item with the note id it restates (one of its neighbours) or None, and why."""
    named_elsewhere: list[tuple[LessonItem, str]]
    """Items whose answer named a note file that is not one of the item's notes."""
    failures: list[str]


def judge_batch(batch: Sequence[LessonItem], nearest: dict[str, list[str]],
                notes: dict[str, str], usage, lock: threading.Lock) -> BatchAnswer:
    """Haiku's answer for each item of the batch. An item with no answer is a failure."""
    from ccmem import llm

    stdin_text = call_input(batch, nearest, notes)
    out = llm._cached_call(RESTATED_CACHE, stdin_text, PROMPT, stdin_text, SCHEMA, usage, lock)
    try:
        answers = {int(a["item"]): a for a in out["answers"]}
    except (KeyError, TypeError, ValueError) as error:
        raise llm.LlmCallError(f"answer not in the restatement schema: {error!r}") from error
    result = BatchAnswer([], [], [])
    for number, item in enumerate(batch, 1):
        answer = answers.get(number)
        if answer is None:
            result.failures.append(f"{item.unit_id}: no answer")
            continue
        named = answer["restates"].strip()
        by_name = {Path(n).name: n for n in nearest[item.unit_id]}
        if named and named not in by_name:
            result.named_elsewhere.append((item, named))
            continue
        result.answered.append((item, by_name.get(named) if named else None,
                                str(answer["reason"]).strip()))
    return result


def note_named(filename: str, projects_root: Path) -> str | None:
    """The one memory note with this file name, or None when none or several have it."""
    if Path(filename).name != filename:
        return None
    found = [path.relative_to(projects_root).as_posix()
             for path in projects_root.glob(f"*/memory/{filename}")]
    return found[0] if len(found) == 1 else None


def check_items(episodes_dir: Path | None = None, store: Path | None = None,
                vectors_path: Path | None = None, projects_root: Path | None = None,
                activity_log: Path | None = None, reason: str = "by hand") -> CheckRun:
    """Check every lesson item not checked before that has a meaning vector, store the
    answers and log the run. Places default to the module's, read at call time."""
    from ccmem import llm

    episodes_dir = episodes_dir or EPISODES_DIR
    store = store or RESTATED_PATH
    vectors_path = vectors_path or VECTORS_PATH
    projects_root = projects_root or PROJECTS_ROOT
    started = time.perf_counter()
    run = CheckRun()
    done = checked_items(store)
    items = [item for item in lesson_items(episodes_dir) if item.unit_id not in done]
    if items:
        nearest, run.without_vectors = nearest_notes(items, vectors_path)
        items = [item for item in items if item.unit_id in nearest]
        notes = {n: text for n in {n for ns in nearest.values() for n in ns}
                 if (text := note_text(n, projects_root)) is not None}
        usage, lock = llm.Usage(), threading.Lock()
        batches = [items[i:i + ITEMS_PER_CALL] for i in range(0, len(items), ITEMS_PER_CALL)]
        answered: list[tuple[LessonItem, str | None, str]] = []
        named_elsewhere: list[tuple[LessonItem, str]] = []

        def work(batch: Sequence[LessonItem]) -> None:
            try:
                result = judge_batch(batch, nearest, notes, usage, lock)
            except llm.LlmCallError as error:
                with lock:
                    run.failures.append(f"{len(batch)} items: {str(error)[:200]}")
                return
            with lock:
                answered.extend(result.answered)
                named_elsewhere.extend(result.named_elsewhere)
                run.failures.extend(result.failures)

        with ThreadPoolExecutor(max_workers=CHECK_CONCURRENCY) as pool:
            list(pool.map(work, batches))
        # An answer naming a note the item was not shown is asked again with that note
        # added to the item's notes; a second such answer is a failure.
        again = []
        for item, named in named_elsewhere:
            note_id = note_named(named, projects_root)
            text = note_text(note_id, projects_root) if note_id else None
            if text is None:
                run.failures.append(f"{item.unit_id}: answer {named[:80]!r} is not one of "
                                    "its notes, nor one memory note")
                continue
            nearest[item.unit_id] = [*nearest[item.unit_id], note_id]
            notes[note_id] = text
            again.append(item)
        named_elsewhere.clear()
        with ThreadPoolExecutor(max_workers=CHECK_CONCURRENCY) as pool:
            list(pool.map(work, [again[i:i + ITEMS_PER_CALL]
                                 for i in range(0, len(again), ITEMS_PER_CALL)]))
        run.failures.extend(f"{item.unit_id}: answer {named[:80]!r} is not one of its notes"
                            for item, named in named_elsewhere)
        checked_at = datetime.now(LOCAL_ZONE).isoformat(timespec="seconds")
        db = open_store(store)
        try:
            db.executemany("INSERT OR REPLACE INTO restated VALUES (?,?,?,?)",
                           [(item.unit_id, note_id, why, checked_at)
                            for item, note_id, why in answered])
            db.commit()
        finally:
            db.close()
        run.checked = len(answered)
        run.matches = [Restatement(item.unit_id, item.text, note_id, why)
                       for item, note_id, why in answered if note_id is not None]
        run.calls, run.cached, run.cost_usd = usage.calls, usage.cached, round(usage.cost_usd, 4)
    run.seconds = round(time.perf_counter() - started, 1)
    if run.checked or run.failures:
        log_activity(Activity.RESTATEMENTS_CHECKED, log=activity_log, reason=reason,
                     checked=run.checked, restated=len(run.matches),
                     without_vectors=run.without_vectors, calls=run.calls,
                     cached=run.cached, cost_usd=run.cost_usd, seconds=run.seconds,
                     failures=run.failures,
                     matches=[f"{m.item_text[:100]} => {m.note_id}" for m in run.matches])
    return run


def stored_matches(store: Path | None = None, episodes_dir: Path | None = None
                   ) -> list[Restatement]:
    """Every item found to restate a note, with its text, newest check first."""
    store = store or RESTATED_PATH
    episodes_dir = episodes_dir or EPISODES_DIR
    if not store.is_file():
        return []
    texts = {item.unit_id: item.text for item in lesson_items(episodes_dir)}
    db = open_store(store)
    try:
        rows = db.execute("SELECT unit_id, note_id, reason FROM restated "
                          "WHERE note_id IS NOT NULL ORDER BY checked_at DESC").fetchall()
    finally:
        db.close()
    return [Restatement(unit_id, texts.get(unit_id, unit_id), note_id, why)
            for unit_id, note_id, why in rows]
