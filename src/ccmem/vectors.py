"""Meaning vectors for every unit the hook can paste, stored next to the notes index.

A unit is a piece of text embedded on its own:
- a memory note: its name and description ("head"), its card ("card", when the note has a
  card for its current text) and each heading or paragraph chunk of its body ("chunkN"),
  each prefixed by the note's name and description;
- a session-summary document: its title and goal ("head"), each heading or paragraph chunk
  of its body ("chunkN") prefixed by the title and goal, and each summary item
  ("item:<key>") prefixed by the title.

A document's similarity to a prompt is that of its best head, card or chunk. Summary items
do not count toward it: one short item matches too many prompts. Their similarities are
returned with the document so the hook can paste the closest items. The store is a SQLite file
with one row per unit: its text hash and float32 vector. build_vectors embeds only units
that are new or whose text changed, and drops units that are gone. The embedding function
is passed in, so the store never loads a model itself.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ccmem.cards import CardStatus, card_status, read_card
from ccmem.episodes_store import session_id_of_document
from ccmem.hook import summary_items
from ccmem.meaning import MeaningHit, item_key
from ccmem.near_copies import ITEM_LABEL_PREFIX

Embed = Callable[[list[str]], np.ndarray]
"""Unit-normalised float32 passage vectors, one row per text."""

EMBED_BATCH = 32
STORE_SCHEMA = """
CREATE TABLE IF NOT EXISTS unit (
    unit_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    label TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass(frozen=True)
class Unit:
    doc_id: str
    label: str
    text: str

    @property
    def unit_id(self) -> str:
        return f"{self.doc_id}#{self.label}"

    @property
    def text_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def note_units(doc_id: str, name: str, description: str, chunks: Sequence[str],
               card: str | None) -> list[Unit]:
    head = f"{name}. {description}".strip()
    units = [Unit(doc_id, "head", head)]
    if card:
        units.append(Unit(doc_id, "card", f"{head}\n{card}"))
    units += [Unit(doc_id, f"chunk{ordinal}", f"{head}\n{text}")
              for ordinal, text in enumerate(chunks)]
    return units


def summary_units(doc_id: str, title: str, goal: str, body: str, chunks: Sequence[str]
                  ) -> list[Unit]:
    head = f"{title}. {goal}".strip()
    units = [Unit(doc_id, "head", head)]
    units += [Unit(doc_id, f"chunk{ordinal}", f"{head}\n{text}")
              for ordinal, text in enumerate(chunks)]
    seen: set[str] = set()
    for item in summary_items(body):
        key = item_key(item.line)
        if key in seen:
            continue
        seen.add(key)
        units.append(Unit(doc_id, ITEM_LABEL_PREFIX + key,
                          f"{title}: {item.kind}: {item.text}"))
    return units


def index_units(index_path: Path, cards_dir: Path, projects_root: Path) -> list[Unit]:
    """Every unit of every document in the notes index. A memory note's card counts only
    when it was written from the note's current text."""
    db = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    try:
        chunks: dict[str, list[str]] = {}
        for note_id, text in db.execute("SELECT note_id, text FROM chunk ORDER BY note_id, ord"):
            chunks.setdefault(note_id, []).append(text)
        rows = db.execute("SELECT id, name, description, body FROM note ORDER BY num").fetchall()
    finally:
        db.close()
    units: list[Unit] = []
    for doc_id, name, description, body in rows:
        if session_id_of_document(doc_id) is not None:
            units += summary_units(doc_id, name, description, body, chunks.get(doc_id, []))
            continue
        card_text = None
        note_file = projects_root / doc_id
        card = read_card(cards_dir, doc_id)
        if card is not None and note_file.is_file() and card_status(
                card, note_file.read_text(encoding="utf-8")) is CardStatus.CURRENT:
            card_text = card.card
        units += note_units(doc_id, name, description, chunks.get(doc_id, []), card_text)
    return units


@dataclass
class VectorBuild:
    """What one build_vectors run did."""

    units: int = 0
    documents: int = 0
    embedded: int = 0
    kept: int = 0
    removed: int = 0
    seconds: float = 0.0


def open_store(store_path: Path) -> sqlite3.Connection:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(store_path)
    db.executescript(STORE_SCHEMA)
    return db


def build_vectors(units: Sequence[Unit], store_path: Path, model: str, embed: Embed,
                  batch: int = EMBED_BATCH) -> VectorBuild:
    """Bring the store in line with units: embed units that are new or changed, keep the
    rest, drop units no longer present. A store made with another model starts over."""
    started = time.perf_counter()
    run = VectorBuild(units=len(units), documents=len({u.doc_id for u in units}))
    db = open_store(store_path)
    try:
        stored_model = db.execute("SELECT value FROM meta WHERE key = 'model'").fetchone()
        if stored_model is None or stored_model[0] != model:
            db.execute("DELETE FROM unit")
            db.execute("INSERT OR REPLACE INTO meta VALUES ('model', ?)", (model,))
        stored = dict(db.execute("SELECT unit_id, text_hash FROM unit"))
        wanted = {unit.unit_id: unit for unit in units}
        gone = [unit_id for unit_id in stored if unit_id not in wanted]
        db.executemany("DELETE FROM unit WHERE unit_id = ?", [(u,) for u in gone])
        run.removed = len(gone)
        pending = [unit for unit in wanted.values() if stored.get(unit.unit_id) != unit.text_hash]
        run.kept = len(wanted) - len(pending)
        for start in range(0, len(pending), batch):
            part = pending[start:start + batch]
            vectors = np.asarray(embed([unit.text for unit in part]), dtype=np.float32)
            db.executemany(
                "INSERT OR REPLACE INTO unit VALUES (?,?,?,?,?)",
                [(u.unit_id, u.doc_id, u.label, u.text_hash, v.tobytes())
                 for u, v in zip(part, vectors, strict=True)])
            run.embedded += len(part)
        db.execute("INSERT OR REPLACE INTO meta VALUES ('built_at', ?)",
                   (time.strftime("%Y-%m-%dT%H:%M:%S%z"),))
        db.commit()
    finally:
        db.close()
    run.seconds = round(time.perf_counter() - started, 2)
    return run


@dataclass
class VectorTable:
    """The stored vectors in memory, searchable by a query vector."""

    doc_ids: list[str]
    labels: list[str]
    matrix: np.ndarray
    doc_rows: dict[str, list[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for row, doc_id in enumerate(self.doc_ids):
            self.doc_rows.setdefault(doc_id, []).append(row)

    @property
    def documents(self) -> int:
        return len(self.doc_rows)

    @classmethod
    def load(cls, store_path: Path, dimension: int) -> VectorTable:
        db = sqlite3.connect(f"file:{store_path}?mode=ro", uri=True)
        try:
            rows = db.execute("SELECT doc_id, label, vector FROM unit ORDER BY doc_id, label"
                              ).fetchall()
        finally:
            db.close()
        matrix = np.zeros((len(rows), dimension), dtype=np.float32)
        for position, (_, _, blob) in enumerate(rows):
            matrix[position] = np.frombuffer(blob, dtype=np.float32)
        return cls(doc_ids=[r[0] for r in rows], labels=[r[1] for r in rows], matrix=matrix)

    def search(self, query: np.ndarray, k: int, hidden: Collection[str] = ()) -> list[MeaningHit]:
        """The k documents whose best head, card or chunk is most similar to the query,
        best first, each with its session-summary item similarities and its card's."""
        if not self.doc_ids:
            return []
        similarity = self.matrix @ np.asarray(query, dtype=np.float32)
        best: list[tuple[float, str, int]] = []
        for doc_id, rows in self.doc_rows.items():
            scoring = [r for r in rows if not self.labels[r].startswith(ITEM_LABEL_PREFIX)]
            if doc_id in hidden or not scoring:
                continue
            row = max(scoring, key=lambda r: similarity[r])
            best.append((float(similarity[row]), doc_id, row))
        best.sort(key=lambda entry: (-entry[0], entry[1]))
        hits = []
        for score, doc_id, row in best[:k]:
            items = {self.labels[r][len(ITEM_LABEL_PREFIX):]: round(float(similarity[r]), 4)
                     for r in self.doc_rows[doc_id]
                     if self.labels[r].startswith(ITEM_LABEL_PREFIX)}
            card = next((round(float(similarity[r]), 4) for r in self.doc_rows[doc_id]
                         if self.labels[r] == "card"), None)
            hits.append(MeaningHit(doc_id=doc_id, similarity=round(score, 4),
                                   unit=self.labels[row].split(":")[0], item_similarity=items,
                                   card_similarity=card))
        return hits
