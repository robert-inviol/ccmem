"""How close two memory notes are in meaning, from the meaning vectors store.

Closeness is the larger of the two notes' head similarity, card similarity and mean-chunk
similarity less CHUNK_MEAN_MARGIN (the mean of a note's chunk vectors runs closer to other
notes than a head or card does). The memory check uses it to find pairs worth judging; the
recall hook uses it to paste one note of a set of near copies. Two session-summary items are
as close as their item vectors. Vectors are read for the asked units only and compared in
plain Python, so the hook loads no numpy.
"""

from __future__ import annotations

import math
import sqlite3
from array import array
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

from ccmem.relevance import ITEM_UNIT_MARK

CHUNK_MEAN_MARGIN = 0.06
"""Subtracted from the mean-chunk similarity, which runs higher than head or card."""
ITEM_LABEL_PREFIX = "item:"
"""Store label of a summary item's vector: the prefix, then the item key."""

Vector = array


def unit_length(vector: Vector) -> Vector | None:
    norm = math.sqrt(math.fsum(x * x for x in vector))
    return array("f", (x / norm for x in vector)) if norm else None


def dot(a: Vector, b: Vector) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


@dataclass
class NoteVectors:
    """Per memory note: its head vector, its card vector and the unit-length mean of its
    chunk vectors."""

    head: dict[str, Vector] = field(default_factory=dict)
    card: dict[str, Vector] = field(default_factory=dict)
    chunks: dict[str, Vector] = field(default_factory=dict)

    @classmethod
    def load(cls, store: Path, doc_ids: Collection[str]) -> NoteVectors:
        """The vectors of the given notes; notes with none stored are left out."""
        found = cls()
        if not doc_ids or not store.is_file():
            return found
        db = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
        chunk_rows: dict[str, list[Vector]] = {}
        try:
            for doc_id in doc_ids:
                rows = db.execute("SELECT label, vector FROM unit WHERE unit_id >= ? "
                                  "AND unit_id < ?", (f"{doc_id}#", f"{doc_id}$")).fetchall()
                for label, blob in rows:
                    vector = array("f", blob)
                    if label == "head":
                        found.head[doc_id] = vector
                    elif label == "card":
                        found.card[doc_id] = vector
                    elif label.startswith("chunk"):
                        chunk_rows.setdefault(doc_id, []).append(vector)
        except sqlite3.OperationalError:
            return cls()
        finally:
            db.close()
        for doc_id, vectors in chunk_rows.items():
            mean = unit_length(array("f", (math.fsum(column) / len(vectors)
                                           for column in zip(*vectors, strict=True))))
            if mean is not None:
                found.chunks[doc_id] = mean
        return found

    def closeness(self, a: str, b: str) -> float | None:
        """None when either note has no head vector (not embedded yet)."""
        if a not in self.head or b not in self.head:
            return None
        scores = [dot(self.head[a], self.head[b])]
        if a in self.card and b in self.card:
            scores.append(dot(self.card[a], self.card[b]))
        if a in self.chunks and b in self.chunks:
            scores.append(dot(self.chunks[a], self.chunks[b]) - CHUNK_MEAN_MARGIN)
        return round(max(scores), 4)


def item_vectors(store: Path, item_unit_ids: Collection[str]) -> dict[str, Vector]:
    """The stored vector of each given summary item, keyed by its unit id
    ("episodes/<session id>#item:<key>"); items with no vector stored are left out."""
    found: dict[str, Vector] = {}
    if not item_unit_ids or not store.is_file():
        return found
    db = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    try:
        for unit_id in item_unit_ids:
            session_folder, _, key = unit_id.partition(ITEM_UNIT_MARK)
            # The session's documents sort between "<folder>/" and "<folder>0".
            row = db.execute("SELECT vector FROM unit WHERE unit_id >= ? AND unit_id < ? "
                              "AND label = ?", (f"{session_folder}/", f"{session_folder}0",
                                                ITEM_LABEL_PREFIX + key)).fetchone()
            if row is not None:
                found[unit_id] = array("f", row[0])
    except sqlite3.OperationalError:
        return {}
    finally:
        db.close()
    return found


def item_closeness(vectors: dict[str, Vector], a: str, b: str) -> float | None:
    """None when either item has no vector (not embedded yet)."""
    if a not in vectors or b not in vectors:
        return None
    return round(dot(vectors[a], vectors[b]), 4)
