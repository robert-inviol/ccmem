"""One index card per memory note: a short, dated statement of what the note establishes,
written by Haiku from the whole redacted note, so the hook can paste it in place of the note.

Cards live in CARDS_DIR, one JSON file per note named by a hash of its note id. Each holds
the note id, a hash of the note text it was written from, the card, a check (what a reader
should verify before acting) and the note's kind. read_card is all the hook needs and loads
no model code; write_cards writes cards for notes that are new or whose text changed.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from ccmem.local_zone import LOCAL_ZONE

from ccmem.paths import DATA_DIR

CARDS_DIR = DATA_DIR / "cards"
CARD_CACHE = DATA_DIR / "cache" / "cards"
CARD_CONCURRENCY = 4

CARD_PROMPT = (
    "You write index cards for a coding agent's memory. On stdin is one memory note the "
    "agent kept. Write a card that another session can rely on without opening the note.\n"
    "card: at most 70 words, plain sentences. Say what the document establishes: the facts, "
    "decisions, rules, commands, names, numbers and state that someone would need, as of "
    "the document's date. Keep identifiers exact (tickets, PRs, hosts, paths, commands). "
    "Prefer the conclusion over the story. Never say whether a memory note exists or is "
    "missing; the reader has the memory store and can see for itself.\n"
    "check: at most 20 words: what could have changed since, that a reader should verify "
    "before acting (for example PR merged, deployed, still open). Empty for standing rules "
    "and stable references.\n"
    "kind: rule (a standing instruction), reference (how something works or where it "
    "is), or state (status of work or a system at a date)."
)
CARD_SCHEMA = {
    "type": "object",
    "properties": {
        "card": {"type": "string"},
        "check": {"type": "string"},
        "kind": {"type": "string", "enum": ["rule", "reference", "state"]},
    },
    "required": ["card", "check", "kind"],
    "additionalProperties": False,
}


class CardStatus(StrEnum):
    """Whether a note has a card for its current text, as logged with each paste."""

    CURRENT = "current"
    MISSING = "none"
    STALE = "stale"


@dataclass(frozen=True)
class Card:
    note_id: str
    content_hash: str
    """sha256 of the note text the card was written from."""
    card: str
    check: str
    kind: str
    written: str


def content_hash(note_text: str) -> str:
    return hashlib.sha256(note_text.encode("utf-8")).hexdigest()


def card_path(cards_dir: Path, note_id: str) -> Path:
    return cards_dir / f"{hashlib.sha256(note_id.encode('utf-8')).hexdigest()[:32]}.json"


def read_card(cards_dir: Path, note_id: str) -> Card | None:
    path = card_path(cards_dir, note_id)
    if not path.is_file():
        return None
    return Card(**json.loads(path.read_text(encoding="utf-8")))


def card_status(card: Card | None, note_text: str) -> CardStatus:
    if card is None:
        return CardStatus.MISSING
    return CardStatus.CURRENT if card.content_hash == content_hash(note_text) else CardStatus.STALE


def write_card(cards_dir: Path, card: Card) -> None:
    cards_dir.mkdir(parents=True, exist_ok=True)
    path = card_path(cards_dir, card.note_id)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(asdict(card), ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class CardSource:
    """A memory note as the card writer sees it: its id, file, name and description."""

    note_id: str
    path: Path
    name: str
    description: str


def card_input(source: CardSource, note_text: str) -> str:
    """The redacted text Haiku writes the card from: a header with the note's date, then the
    whole note."""
    from ccmem.redact import redact_text

    date = datetime.fromtimestamp(source.path.stat().st_mtime, LOCAL_ZONE).date().isoformat()
    return (f"Document: {source.note_id} (memory note)\nDate: {date}\nTitle: {source.name}\n"
            f"Description: {redact_text(source.description).text}\n\n"
            f"{redact_text(note_text).text}")


@dataclass
class CardRun:
    """What one write_cards run did."""

    notes: int = 0
    written: int = 0
    unchanged: int = 0
    removed: int = 0
    failures: dict[str, str] = field(default_factory=dict)
    """Note id to error, for notes whose card could not be written."""
    model_calls: int = 0
    cached: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0


def write_cards(sources: Sequence[CardSource], cards_dir: Path = CARDS_DIR,
                cache_dir: Path = CARD_CACHE) -> CardRun:
    """Write a card for each note that has none or whose text changed since its card, at
    most CARD_CONCURRENCY model calls at a time, and remove cards of notes not in sources."""
    from concurrent.futures import ThreadPoolExecutor

    from ccmem import llm

    started = time.perf_counter()
    run = CardRun(notes=len(sources))
    pending: list[tuple[CardSource, str]] = []
    for source in sources:
        text = source.path.read_text(encoding="utf-8")
        if card_status(read_card(cards_dir, source.note_id), text) is CardStatus.CURRENT:
            run.unchanged += 1
        else:
            pending.append((source, text))
    usage = llm.Usage()
    lock = threading.Lock()

    def work(item: tuple[CardSource, str]) -> None:
        source, text = item
        stdin_text = card_input(source, text)
        try:
            out = llm._cached_call(cache_dir, stdin_text, CARD_PROMPT, stdin_text, CARD_SCHEMA,
                                   usage, lock)
        except llm.LlmCallError as error:
            with lock:
                run.failures[source.note_id] = str(error)[:300]
            return
        write_card(cards_dir, Card(
            note_id=source.note_id, content_hash=content_hash(text), card=out["card"].strip(),
            check=out["check"].strip(), kind=out["kind"],
            written=datetime.now(LOCAL_ZONE).isoformat(timespec="seconds")))
        with lock:
            run.written += 1

    with ThreadPoolExecutor(max_workers=CARD_CONCURRENCY) as pool:
        list(pool.map(work, pending))
    run.removed = remove_orphan_cards(cards_dir, {source.note_id for source in sources})
    run.model_calls, run.cached = usage.calls, usage.cached
    run.cost_usd = round(usage.cost_usd, 4)
    run.seconds = round(time.perf_counter() - started, 2)
    return run


def remove_orphan_cards(cards_dir: Path, note_ids: set[str]) -> int:
    """Delete the cards of notes not in note_ids; returns how many."""
    if not cards_dir.is_dir():
        return 0
    removed = 0
    for path in cards_dir.glob("*.json"):
        if json.loads(path.read_text(encoding="utf-8"))["note_id"] not in note_ids:
            path.unlink()
            removed += 1
    return removed
