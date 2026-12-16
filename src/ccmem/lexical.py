"""Entity and BM25 retrieval over an index built by ccmem.build.

This module imports neither numpy nor an embedding model, so the hook path stays fast.
The cue passes through redact_text before it is matched.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ccmem.entities import Entity, EntityExtractor, EntityKind, Vocabulary, path_matches
from ccmem.redact import redact_text
from ccmem.types import Cue, Hit, Representation

ENTITY_SOURCE: dict[Representation, str] = {
    Representation.R0_NAME_DESCRIPTION: "r0",
    Representation.R1_BODY: "r1",
    Representation.R2_CHUNKS: "r1",
    Representation.R3_SUMMARY: "r3",
}

RRF_K = 60
CANDIDATES = 50
CHUNK_CANDIDATES = 200
MAX_QUERY_TERMS = 64

ENTITY_WEIGHTS: dict[EntityKind, float] = {
    EntityKind.TICKET: 3.0,
    EntityKind.PR: 1.5,
    EntityKind.SITE: 2.0,
    EntityKind.IDENT: 2.0,
    EntityKind.PATH: 2.0,
    EntityKind.FILE: 1.5,
    EntityKind.HOST: 1.5,
    EntityKind.REPO: 1.0,
    EntityKind.PERSON: 0.5,
}
REPO_QUALIFIED_PR_WEIGHT = 3.0
STRONG_ENTITY_SCORE = 1.5
"""Hybrid rankings put notes whose strong-entity score reaches this ahead of the fused
list. Each match adds its weight times its IDF, so an entity many notes share falls short."""
WEAK_ENTITY_BONUS = 0.008
"""The most weak entities add to a fused score: half of one first place in RRF."""
WEAK_ENTITY_SATURATION = 2.0
"""Weak-entity score at which the bonus reaches WEAK_ENTITY_BONUS."""
WEAK_SHARE_IN_ENTITY_RANKING = 0.1
"""Weight of the weak-entity score in the entity-only ranking."""

_STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from has have how i if in into is it its "
    "me my no not of on or our so that the their them then there these this to us was we "
    "what when where which who why will with you your".split()
)
_WORD = re.compile(r"[A-Za-z0-9]+")


@dataclass
class LexicalIndex:
    db: sqlite3.Connection
    extractor: EntityExtractor
    note_count: int
    entity_df: dict[tuple[str, str, str], int]
    path_entities: dict[str, list[tuple[str, str]]]
    about_entities: frozenset[tuple[str, str, str]] = frozenset()
    """(note_id, kind, value) for entities in a note's name or description."""
    lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def load(cls, db: sqlite3.Connection) -> LexicalIndex:
        info = dict(db.execute("SELECT key, value FROM build_info WHERE key = 'vocabulary'"))
        entity_df: dict[tuple[str, str, str], int] = defaultdict(int)
        path_entities: dict[str, list[tuple[str, str]]] = defaultdict(list)
        about_entities: set[tuple[str, str, str]] = set()
        for note_id, source, kind, value in db.execute(
            "SELECT note_id, source, kind, value FROM entity"
        ):
            entity_df[(source, kind, value)] += 1
            if source == ENTITY_SOURCE[Representation.R0_NAME_DESCRIPTION]:
                about_entities.add((note_id, kind, value))
            if kind == EntityKind.PATH:
                path_entities[source].append((note_id, value))
        (note_count,) = db.execute("SELECT count(*) FROM note").fetchone()
        return cls(
            db=db,
            extractor=EntityExtractor(Vocabulary.from_json(info["vocabulary"])),
            note_count=note_count,
            entity_df=dict(entity_df),
            path_entities=dict(path_entities),
            about_entities=frozenset(about_entities),
        )

    @classmethod
    def open_read_only(cls, path: Path) -> LexicalIndex:
        if not path.is_file():
            raise FileNotFoundError(f"index not found: {path}")
        return cls.load(sqlite3.connect(f"file:{path}?mode=ro", uri=True))


@dataclass
class EntityMatch:
    """A note's strong- and weak-entity scores for a cue and the cue entities
    ("kind:value") it matched."""

    strong: float = 0.0
    weak: float = 0.0
    entities: list[str] = field(default_factory=list)

    def add(self, entity: Entity, value: float) -> None:
        if entity.strong:
            self.strong += value
        else:
            self.weak += value
        self.entities.append(f"{entity.kind.value}:{entity.value}")

    @property
    def weak_bonus(self) -> float:
        return WEAK_ENTITY_BONUS * min(1.0, self.weak / WEAK_ENTITY_SATURATION)

    @property
    def in_strong_tier(self) -> bool:
        return self.strong >= STRONG_ENTITY_SCORE


@dataclass(frozen=True)
class LexicalHit:
    """A ranked note; strong_tier when its strong-entity score put it ahead of the fused
    list, and bm25 its BM25 score for the cue (0.0 when BM25 did not return it)."""

    note_id: str
    score: float
    entity_hits: tuple[str, ...]
    strong_tier: bool
    bm25: float


def _tool_event_detail(tool_event: str) -> str:
    """A tool event without its leading tool name: the name says which tool, not what work."""
    name, separator, detail = tool_event.partition(": ")
    return detail if separator and " " not in name else tool_event


def cue_text(cue: Cue) -> str:
    """Redacted cue text: the prompt, then each tool event's detail on its own line."""
    parts = [cue.prompt, *map(_tool_event_detail, cue.tool_events)]
    return redact_text("\n".join(p for p in parts if p)).text


def ranked(scores: dict[str, float], k: int) -> list[Hit]:
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [Hit(note_id=note_id, score=score) for note_id, score in ordered[:k]]


def _idf(note_count: int, df: int) -> float:
    """Inverse document frequency scaled to 1.0 for an entity only one note has."""
    return math.log(1 + note_count / df) / math.log(1 + note_count)


def _entity_weight(entity: Entity) -> float:
    if entity.kind == EntityKind.PR and not entity.value.startswith("#"):
        return REPO_QUALIFIED_PR_WEIGHT
    return ENTITY_WEIGHTS[entity.kind]


CROSS_REFERENCE_KINDS = frozenset({EntityKind.TICKET, EntityKind.PR})
BODY_MENTION_FACTOR = 0.5
"""Weight of a ticket or PR a note names only in its body: notes cite each other's tickets."""


def _mention_factor(index: LexicalIndex, note_id: str, entity: Entity) -> float:
    if entity.kind not in CROSS_REFERENCE_KINDS:
        return 1.0
    if (note_id, entity.kind.value, entity.value) in index.about_entities:
        return 1.0
    return BODY_MENTION_FACTOR


def entity_matches(index: LexicalIndex, text: str,
                   representation: Representation) -> dict[str, EntityMatch]:
    """Per note, the cue entities it shares, each adding its weight times its IDF to the
    note's strong or weak score. A cue path matches every note path it is a prefix or
    suffix of, and its IDF counts all the notes it matched."""
    source = ENTITY_SOURCE[representation]
    cue_entities = index.extractor.extract(text)
    matches: dict[str, EntityMatch] = defaultdict(EntityMatch)
    n = index.note_count
    sql = "SELECT note_id FROM entity WHERE source = ? AND kind = ? AND value = ?"
    for entity in sorted(cue_entities):
        if entity.kind == EntityKind.PATH:
            continue
        df = index.entity_df.get((source, entity.kind.value, entity.value), 0)
        if not df:
            continue
        value = _entity_weight(entity) * _idf(n, df)
        with index.lock:
            rows = index.db.execute(sql, (source, entity.kind.value, entity.value)).fetchall()
        for (note_id,) in rows:
            matches[note_id].add(entity, value * _mention_factor(index, note_id, entity))
    note_paths = index.path_entities.get(source, [])
    for entity in sorted(e for e in cue_entities if e.kind == EntityKind.PATH):
        owners = {note_id for note_id, note_path in note_paths
                  if path_matches(entity.value, note_path)}
        if not owners:
            continue
        value = ENTITY_WEIGHTS[EntityKind.PATH] * _idf(n, len(owners))
        for note_id in sorted(owners):
            matches[note_id].add(entity, value)
    return dict(matches)


def entity_scores(index: LexicalIndex, text: str,
                  representation: Representation) -> dict[str, float]:
    """Entity-only ranking: the strong-entity score, with weak entities breaking ties."""
    return {note_id: m.strong + WEAK_SHARE_IN_ENTITY_RANKING * m.weak
            for note_id, m in entity_matches(index, text, representation).items()}


def query_words(text: str) -> list[str]:
    """The distinct non-stopword words of the text, lower case, at most MAX_QUERY_TERMS."""
    words: list[str] = []
    seen: set[str] = set()
    for word in _WORD.findall(text):
        lowered = word.lower()
        if lowered in _STOPWORDS or len(lowered) < 2 or lowered in seen:
            continue
        seen.add(lowered)
        words.append(lowered)
        if len(words) >= MAX_QUERY_TERMS:
            break
    return words


def query_terms(text: str) -> int:
    """Number of terms in the BM25 query for the text."""
    return len(query_words(text))


def fts_query(text: str) -> str | None:
    """OR of the distinct non-stopword terms, each quoted for FTS5."""
    words = query_words(text)
    return " OR ".join(f'"{word}"' for word in words) if words else None


def bm25_scores(index: LexicalIndex, text: str,
                representation: Representation) -> dict[str, float]:
    query = fts_query(text)
    if query is None:
        return {}
    if representation == Representation.R2_CHUNKS:
        sql = ("SELECT note_id, bm25(fts_r2) FROM fts_r2 WHERE fts_r2 MATCH ? "
               "ORDER BY bm25(fts_r2) LIMIT ?")
        limit = CHUNK_CANDIDATES
    else:
        table = f"fts_{representation.value}"
        sql = (f"SELECT note_id, bm25({table}) FROM {table} WHERE {table} MATCH ? "
               f"ORDER BY bm25({table}) LIMIT ?")
        limit = CANDIDATES
    with index.lock:
        rows = index.db.execute(sql, (query, limit)).fetchall()
    scores: dict[str, float] = {}
    for note_id, rank in rows:
        scores[note_id] = max(scores.get(note_id, -math.inf), -rank)
    return scores


def rrf(*rankings: dict[str, float]) -> dict[str, float]:
    fused: dict[str, float] = defaultdict(float)
    for scores in rankings:
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        for rank, (note_id, _) in enumerate(ordered, start=1):
            fused[note_id] += 1.0 / (RRF_K + rank)
    return dict(fused)


def entity_first(matches: dict[str, EntityMatch], fused: dict[str, float]) -> dict[str, float]:
    """Notes in the strong-entity tier first (by strong score), then the rest by their
    fused score. Weak entities add at most WEAK_ENTITY_BONUS to either. Fused scores stay
    below 1, strong-tier scores are 1 or more."""
    strongest = max((m.strong for m in matches.values()), default=0.0)
    scores = dict(fused)
    for note_id, match in matches.items():
        base = fused.get(note_id, 0.0) + match.weak_bonus
        if match.in_strong_tier:
            scores[note_id] = 1.0 + match.strong / strongest + base
        elif base:
            scores[note_id] = base
    return scores


def strong_scores(matches: dict[str, EntityMatch]) -> dict[str, float]:
    return {note_id: m.strong for note_id, m in matches.items() if m.strong}


def lexical_hybrid(index: LexicalIndex, text: str, representation: Representation
                   ) -> tuple[dict[str, float], dict[str, EntityMatch], dict[str, float]]:
    """Scores with strong-entity matches first, then the rest by RRF of the strong-entity
    and BM25 rankings; each note's entity match; and the BM25 scores."""
    matches = entity_matches(index, text, representation)
    bm25 = bm25_scores(index, text, representation)
    fused = rrf(strong_scores(matches), bm25)
    return entity_first(matches, fused), matches, bm25


def lexical_search(index: LexicalIndex, cue: Cue, representation: Representation,
                   k: int) -> list[LexicalHit]:
    """Top-k notes by lexical hybrid score, each with the cue entities it matched."""
    scores, matches, bm25 = lexical_hybrid(index, cue_text(cue), representation)
    hits = []
    for hit in ranked(scores, k):
        match = matches.get(hit.note_id)
        hits.append(LexicalHit(
            note_id=hit.note_id,
            score=hit.score,
            entity_hits=tuple(match.entities) if match else (),
            strong_tier=bool(match and match.in_strong_tier),
            bm25=bm25.get(hit.note_id, 0.0),
        ))
    return hits
