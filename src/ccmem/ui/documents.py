"""Readable names and kinds for documents in the notes index: memory notes and the
documents of session summaries."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ccmem.episodes_store import session_id_of_document
from ccmem.ui.theme import note_kind


@dataclass(frozen=True)
class DocumentInfo:
    document_id: str
    title: str
    kind: str
    """rule, reference, state or other for a memory note; summary for a session summary."""


def describe(notes_index: Path, document_ids: Iterable[str]) -> dict[str, DocumentInfo]:
    """Title and kind of each document; one missing from the index keeps its file name."""
    ids = sorted(set(document_ids))
    rows: dict[str, tuple[str, str]] = {}
    if ids and notes_index.is_file():
        db = sqlite3.connect(f"file:{notes_index}?mode=ro", uri=True)
        try:
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = ",".join("?" * len(chunk))
                rows.update({doc: (name, kind) for doc, name, kind in db.execute(
                    f"SELECT id, name, kind FROM note WHERE id IN ({marks})", chunk)})
        finally:
            db.close()
    found = {}
    for document_id in ids:
        name, kind = rows.get(document_id, (None, ""))
        if session_id_of_document(document_id) is not None:
            found[document_id] = DocumentInfo(
                document_id, f'past session "{name}"' if name else "past session (gone)",
                "summary")
        else:
            found[document_id] = DocumentInfo(document_id, Path(document_id).name,
                                              note_kind(kind) if name else "other")
    return found
