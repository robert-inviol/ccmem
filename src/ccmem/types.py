"""Shared types for the index and the evaluation harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Retriever(StrEnum):
    ENTITY = "entity"
    BM25 = "bm25"
    VECTOR = "vector"
    HYBRID = "hybrid"
    HYBRID_GRAPH = "hybrid_graph"
    LEXICAL_HYBRID = "lexical_hybrid"
    LLM_SELECT = "llm_select"


class Representation(StrEnum):
    """Which view of a note is searched (PLAN.md, Note representations)."""

    R0_NAME_DESCRIPTION = "r0"
    R1_BODY = "r1"
    R2_CHUNKS = "r2"
    R3_SUMMARY = "r3"


class EmbeddingModel(StrEnum):
    BGE_SMALL = "BAAI/bge-small-en-v1.5"
    BGE_M3 = "BAAI/bge-m3"


@dataclass(frozen=True)
class Cue:
    """A query from a live session: Q1 uses prompt only, Q2 adds tool_events."""

    prompt: str
    tool_events: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Hit:
    note_id: str
    score: float
