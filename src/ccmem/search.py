"""Retrieve notes for a cue from data/index.sqlite.

The cue passes through redact_text before it is matched, embedded or sent to Haiku.
Chunk-level scores aggregate to their note by max. Entity and BM25 retrieval live in
ccmem.lexical; this module adds the vector, hybrid, graph and LLM retrievers.
"""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ccmem import llm
from ccmem.build import connect, vec_table
from ccmem.embedding import embed_query, query_timings
from ccmem.entities import EntityKind
from ccmem.lexical import (
    CANDIDATES,
    CHUNK_CANDIDATES,
    ENTITY_SOURCE,
    LexicalIndex,
    bm25_scores,
    cue_text,
    entity_first,
    entity_matches,
    entity_scores,
    lexical_hybrid,
    ranked,
    rrf,
)
from ccmem.paths import INDEX_PATH
from ccmem.types import Cue, EmbeddingModel, Hit, Representation, Retriever

GRAPH_SEEDS = 10
LINK_DECAY = 0.4
SHARED_ENTITY_DECAY = 0.25
SHARED_ENTITY_MAX_DF = 5


class SearchConfigError(ValueError):
    pass


@dataclass
class _Index:
    lexical: LexicalIndex
    note_entities: dict[str, dict[str, set[tuple[str, str]]]]
    links: dict[str, set[str]]
    num_to_id: dict[int, str]
    chunk_to_note: dict[int, str]
    manifest: str
    filename_to_id: dict[str, str]

    @property
    def db(self) -> sqlite3.Connection:
        return self.lexical.db

    @property
    def lock(self) -> threading.Lock:
        return self.lexical.lock


_index: _Index | None = None
_index_lock = threading.Lock()


def open_index(path: Path = INDEX_PATH) -> None:
    """Load (or reload) the index searched by search()."""
    global _index
    db = connect(path)
    lexical = LexicalIndex.load(db)
    note_rows = db.execute("SELECT num, id, folder, filename, description FROM note ORDER BY num").fetchall()
    note_entities: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    for note_id, source, kind, value in db.execute("SELECT note_id, source, kind, value FROM entity"):
        note_entities[source][note_id].add((kind, value))
    links: dict[str, set[str]] = defaultdict(set)
    for src, dst in db.execute("SELECT src_note_id, dst_note_id FROM link WHERE dst_note_id IS NOT NULL"):
        if src != dst:
            links[src].add(dst)
            links[dst].add(src)
    manifest_lines = []
    filename_to_id: dict[str, str] = {}
    filename_counts: dict[str, int] = defaultdict(int)
    for _, _, _, filename, _ in note_rows:
        filename_counts[filename] += 1
    for _, note_id, _, filename, description in note_rows:
        manifest_lines.append(f"- {note_id}: {description}")
        filename_to_id[note_id] = note_id
        if filename_counts[filename] == 1:
            filename_to_id[filename] = note_id
    _index = _Index(
        lexical=lexical,
        note_entities={s: dict(v) for s, v in note_entities.items()},
        links=dict(links),
        num_to_id={num: note_id for num, note_id, *_ in note_rows},
        chunk_to_note=dict(db.execute("SELECT id, note_id FROM chunk")),
        manifest="\n".join(manifest_lines),
        filename_to_id=filename_to_id,
    )


def _get_index() -> _Index:
    with _index_lock:
        if _index is None:
            open_index()
    assert _index is not None
    return _index


def _vector_scores(index: _Index, text: str, representation: Representation,
                   model: EmbeddingModel) -> dict[str, float]:
    started = time.perf_counter()
    vector = embed_query(model, text)
    query_timings.record(model.value, started)
    table = vec_table(model, representation)
    chunked = representation == Representation.R2_CHUNKS
    limit = CHUNK_CANDIDATES if chunked else CANDIDATES
    with index.lock:
        rows = index.db.execute(
            f"SELECT rowid, distance FROM {table} WHERE embedding MATCH ? AND k = ?",
            (vector.tobytes(), limit),
        ).fetchall()
    mapping = index.chunk_to_note if chunked else index.num_to_id
    scores: dict[str, float] = {}
    for rowid, distance in rows:
        note_id = mapping[rowid]
        scores[note_id] = max(scores.get(note_id, -math.inf), 1.0 - distance)
    return scores


def _hybrid_scores(index: _Index, text: str, representation: Representation,
                   model: EmbeddingModel) -> dict[str, float]:
    """Strong-entity matches first, then the rest by RRF of BM25 and VECTOR."""
    return entity_first(
        entity_matches(index.lexical, text, representation),
        rrf(bm25_scores(index.lexical, text, representation),
            _vector_scores(index, text, representation, model)),
    )


def _graph_scores(index: _Index, hybrid: dict[str, float],
                  representation: Representation) -> dict[str, float]:
    """Rank-based scores (1/rank) over the hybrid ranking, plus down-weighted credit to
    one-hop neighbours of the top seeds through links and shared rare entities."""
    ordered = sorted(hybrid.items(), key=lambda item: (-item[1], item[0]))
    scores = {note_id: 1.0 / rank for rank, (note_id, _) in enumerate(ordered, start=1)}
    source = ENTITY_SOURCE[representation]
    note_entities = index.note_entities.get(source, {})
    rare_owners: dict[tuple[str, str], list[str]] = defaultdict(list)
    for note_id, entities in note_entities.items():
        for kind, value in entities:
            if index.lexical.entity_df.get((source, kind, value), 0) <= SHARED_ENTITY_MAX_DF \
                    and kind != EntityKind.PERSON:
                rare_owners[(kind, value)].append(note_id)
    boosts: dict[str, float] = defaultdict(float)
    for rank, (seed, _) in enumerate(ordered[:GRAPH_SEEDS], start=1):
        seed_score = 1.0 / rank
        neighbours: dict[str, float] = {}
        for linked in index.links.get(seed, ()):
            neighbours[linked] = LINK_DECAY
        for entity in note_entities.get(seed, ()):
            for other in rare_owners.get(entity, ()):
                if other != seed:
                    neighbours[other] = max(neighbours.get(other, 0.0), SHARED_ENTITY_DECAY)
        for neighbour, decay in neighbours.items():
            boosts[neighbour] = max(boosts[neighbour], decay * seed_score)
    for note_id, boost in boosts.items():
        scores[note_id] = scores.get(note_id, 0.0) + boost
    return scores


def _llm_select(index: _Index, text: str) -> dict[str, float]:
    selected = llm.select_memories(text, index.manifest)
    scores: dict[str, float] = {}
    for position, name in enumerate(selected):
        name = name.strip()
        note_id = index.filename_to_id.get(name) or index.filename_to_id.get(name.removeprefix("- "))
        if note_id and note_id not in scores:
            scores[note_id] = 1.0 / (position + 1)
    return scores


def search(cue: Cue, retriever: Retriever, representation: Representation,
           model: EmbeddingModel | None, k: int = 10) -> list[Hit]:
    """Top-k notes for the cue. VECTOR, HYBRID and HYBRID_GRAPH need a model; ENTITY,
    BM25, LEXICAL_HYBRID and LLM_SELECT ignore it. LLM_SELECT always reads the R0 manifest."""
    index = _get_index()
    text = cue_text(cue)
    if retriever in (Retriever.VECTOR, Retriever.HYBRID, Retriever.HYBRID_GRAPH) and model is None:
        raise SearchConfigError(f"{retriever} needs an embedding model")
    match retriever:
        case Retriever.ENTITY:
            scores = entity_scores(index.lexical, text, representation)
        case Retriever.BM25:
            scores = bm25_scores(index.lexical, text, representation)
        case Retriever.LEXICAL_HYBRID:
            scores, _, _ = lexical_hybrid(index.lexical, text, representation)
        case Retriever.VECTOR:
            scores = _vector_scores(index, text, representation, model)
        case Retriever.HYBRID:
            scores = _hybrid_scores(index, text, representation, model)
        case Retriever.HYBRID_GRAPH:
            scores = _graph_scores(index, _hybrid_scores(index, text, representation, model),
                                   representation)
        case Retriever.LLM_SELECT:
            scores = _llm_select(index, text)
    return ranked(scores, k)
