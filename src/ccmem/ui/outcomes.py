"""Usefulness of pasted memories for the views: whether the session used a pasted memory,
ignored it or contradicted it, which memories are disputed, and the relevance probability
the search gave each candidate.

Judgements live in the usefulness record (ccmem.usefulness), one per paste and unit, keyed
by the shadow-log record id of the paste. A view passes the log records it covers; only
judgements of pastes among those records count, so a view's window applies to them too.
A unit maps to the document it was pasted as: a note's card is the note, a summary item
belongs to the summary document the paste record lists it under. When several items of one
summary were judged for one paste, the document's outcome is contradicted if any item was,
else used if any was, else ignored. Records written before units were logged map a note
paste to the note itself; their summary pastes have no judgement and read "not recorded".
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ccmem import usefulness
from ccmem.usefulness import Outcome, read_judgements

OUTCOMES = ("used", "ignored", "contradicted")
RELEVANCE_KEYS = ("probability",)
NOT_RECORDED = "not recorded"
OUTCOME_RANK = {Outcome.IGNORED: 0, Outcome.USED: 1, Outcome.CONTRADICTED: 2}


@dataclass
class Judgement:
    ts: str
    session_id: str | None
    document_id: str
    outcome: str
    recall_id: str | None
    reason: str | None


@dataclass
class Dispute:
    ts: str
    session_id: str | None
    document_id: str
    reason: str | None


def relevance(hit: dict[str, Any]) -> float | None:
    """The relevance probability logged with a candidate, if any."""
    for key in RELEVANCE_KEYS:
        value = hit.get(key)
        if isinstance(value, int | float):
            return float(value)
    return None


def unit_documents(records: list[dict[str, Any]]) -> dict[tuple[str, str], str]:
    """(paste record id, unit id) to the document the unit was pasted as."""
    mapping: dict[tuple[str, str], str] = {}
    for record in records:
        paste_id = record.get("id")
        if not paste_id or not record.get("injected"):
            continue
        hits = {hit.get("note_id"): hit for hit in record.get("hits", [])}
        for document_id in record["injected"]:
            for unit_id in hits.get(document_id, {}).get("units") or [document_id]:
                mapping[(paste_id, unit_id)] = document_id
    return mapping


def judgements(records: list[dict[str, Any]], store: Path | None = None) -> list[Judgement]:
    """The outcome of each pasted document among the given log records, oldest first."""
    mapping = unit_documents(records)
    if not mapping:
        return []
    grouped: dict[tuple[str, str], list[usefulness.Judgement]] = defaultdict(list)
    for judgement in read_judgements(store or usefulness.USEFULNESS_PATH):
        document_id = mapping.get((judgement.paste_id, judgement.unit_id))
        if document_id is not None:
            grouped[(judgement.paste_id, document_id)].append(judgement)
    found = []
    for (paste_id, document_id), units in grouped.items():
        deciding = max(units, key=lambda j: OUTCOME_RANK[j.outcome])
        reason = deciding.reason + (f" ({len(units)} items judged)" if len(units) > 1 else "")
        found.append(Judgement(ts=deciding.paste_ts, session_id=deciding.session_id,
                               document_id=document_id, outcome=deciding.outcome.value,
                               recall_id=paste_id, reason=reason))
    return sorted(found, key=lambda j: j.ts)


def disputes(records: list[dict[str, Any]], store: Path | None = None) -> list[Dispute]:
    """Documents a session found wrong after they were pasted, oldest first."""
    return [Dispute(ts=j.ts, session_id=j.session_id, document_id=j.document_id,
                    reason=j.reason)
            for j in judgements(records, store) if j.outcome == Outcome.CONTRADICTED.value]


def outcome_by_paste(found: list[Judgement]) -> dict[tuple[str | None, str], Judgement]:
    """The judgement per (recall record id, document)."""
    return {(judgement.recall_id, judgement.document_id): judgement for judgement in found}
