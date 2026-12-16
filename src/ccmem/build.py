"""Rebuild an index from the memory notes.

Every piece of note text passes through redact_text before it is chunked, summarised,
embedded or stored.

    uv run python -m ccmem.build                              experiment index, data/index.sqlite
    uv run python -m ccmem.build --lexical-only --folders all shadow index, data/shadow-index.sqlite

A lexical-only build writes notes, chunks, entities, links and FTS tables, with no Haiku
summaries and no embeddings.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import sqlite_vec

from ccmem.chunking import chunk_body
from ccmem.embedding import MODEL_SPECS, embed_passages
from ccmem.entities import Entity, EntityExtractor, Vocabulary
from ccmem.llm import Summary, Usage, summarise_many
from ccmem.notes import CORPUS_FOLDERS, Note, load_corpus, memory_folders
from ccmem.paths import INDEX_PATH, SHADOW_INDEX_PATH
from ccmem.redact import redact_text
from ccmem.types import EmbeddingModel, Representation

Summariser = Callable[[dict[str, str]], tuple[dict[str, Summary], dict[str, str], Usage]]

SCHEMA = """
CREATE TABLE note (
    num INTEGER PRIMARY KEY,
    id TEXT UNIQUE NOT NULL,
    folder TEXT NOT NULL,
    path TEXT NOT NULL,
    filename TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    kind TEXT NOT NULL,
    as_of TEXT NOT NULL,
    body TEXT NOT NULL,
    summary TEXT,
    summary_kind TEXT
);
CREATE TABLE chunk (
    id INTEGER PRIMARY KEY,
    note_id TEXT NOT NULL REFERENCES note(id),
    ord INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE entity (
    note_id TEXT NOT NULL REFERENCES note(id),
    source TEXT NOT NULL,
    kind TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (note_id, source, kind, value)
);
CREATE INDEX entity_value ON entity(source, kind, value);
CREATE TABLE link (
    src_note_id TEXT NOT NULL REFERENCES note(id),
    dst_name TEXT NOT NULL,
    dst_note_id TEXT REFERENCES note(id)
);
CREATE TABLE build_info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE VIRTUAL TABLE fts_r0 USING fts5(note_id UNINDEXED, text, tokenize='porter unicode61');
CREATE VIRTUAL TABLE fts_r1 USING fts5(note_id UNINDEXED, text, tokenize='porter unicode61');
CREATE VIRTUAL TABLE fts_r2 USING fts5(chunk_id UNINDEXED, note_id UNINDEXED, text, tokenize='porter unicode61');
CREATE VIRTUAL TABLE fts_r3 USING fts5(note_id UNINDEXED, text, tokenize='porter unicode61');
"""


def model_key(model: EmbeddingModel) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.value.split("/")[-1].lower()).strip("_")


def vec_table(model: EmbeddingModel, representation: Representation) -> str:
    return f"vec_{model_key(model)}_{representation.value}"


def connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, check_same_thread=False)
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.enable_load_extension(False)
    return connection


def redact_note(note: Note) -> Note:
    return replace(
        note,
        name=redact_text(note.name).text,
        description=redact_text(note.description).text,
        body=redact_text(note.body).text,
        links=tuple(redact_text(link).text for link in note.links),
    )


def r0_text(note: Note) -> str:
    return f"{note.name}\n{note.description}"


def r1_text(note: Note) -> str:
    return f"{note.name}\n{note.description}\n\n{note.body}"


def r3_text(summary: Summary) -> str:
    return f"{summary.summary}\nEntities: {', '.join(summary.entities)}\nKind: {summary.kind}"


def slug(text: str) -> str:
    return re.sub(r"\.md$", "", text.strip().lower()).replace("_", "-")


def resolve_links(notes: list[Note]) -> list[tuple[str, str, str | None]]:
    """(src, dst_name, dst_note_id) with dst resolved by name or filename slug,
    preferring a note in the source's folder."""
    by_slug: dict[str, list[Note]] = {}
    for note in notes:
        for key in {slug(note.name), slug(Path(note.id).stem)}:
            by_slug.setdefault(key, []).append(note)
    rows = []
    for note in notes:
        for link in note.links:
            candidates = by_slug.get(slug(link), [])
            same_folder = [c for c in candidates if c.folder == note.folder]
            target = (same_folder or candidates or [None])[0]
            rows.append((note.id, link, target.id if target else None))
    return rows


def no_summaries(texts: dict[str, str]) -> tuple[dict[str, Summary], dict[str, str], Usage]:
    """Summariser for a lexical-only build: no Haiku call, no summaries."""
    return {}, {}, Usage()


def _vec_blob(vector: np.ndarray) -> bytes:
    return np.ascontiguousarray(vector, dtype=np.float32).tobytes()


@dataclass
class BuildReport:
    notes: int
    chunks: int
    entities: int
    links: int
    resolved_links: int
    vectors: int
    parse_failures: list[tuple[str, str]]
    summary_failures: dict[str, str]
    usage: Usage
    seconds: float
    stage_seconds: dict[str, float]


def build_index(
    notes: list[Note],
    out_path: Path,
    models: list[EmbeddingModel],
    summariser: Summariser = summarise_many,
    parse_failures: list[tuple[str, str]] | None = None,
) -> BuildReport:
    started = time.perf_counter()
    stages: dict[str, float] = {}

    def stage(label: str, since: float) -> float:
        now = time.perf_counter()
        stages[label] = round(now - since, 2)
        return now

    mark = time.perf_counter()
    notes = [redact_note(n) for n in notes]
    vocabulary = Vocabulary.learn(r1_text(n) for n in notes)
    extractor = EntityExtractor(vocabulary)
    chunks = {n.id: chunk_body(n.body) for n in notes}
    mark = stage("redact_parse_chunk", mark)

    summaries, summary_failures, usage = summariser({n.id: r1_text(n) for n in notes})
    summaries = {
        note_id: Summary(
            summary=redact_text(s.summary).text,
            entities=[redact_text(e).text for e in s.entities],
            kind=s.kind,
        )
        for note_id, s in summaries.items()
    }
    mark = stage("summaries", mark)

    tmp_path = out_path.with_suffix(".building")
    tmp_path.unlink(missing_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    db = connect(tmp_path)
    db.executescript(SCHEMA)
    note_num: dict[str, int] = {}
    for num, note in enumerate(notes, start=1):
        note_num[note.id] = num
        summary = summaries.get(note.id)
        db.execute(
            "INSERT INTO note VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (num, note.id, note.folder, str(note.path), Path(note.id).name, note.name,
             note.description, note.kind, note.as_of, note.body,
             summary.summary if summary else None, summary.kind if summary else None),
        )
        db.execute("INSERT INTO fts_r0 VALUES (?,?)", (note.id, r0_text(note)))
        db.execute("INSERT INTO fts_r1 VALUES (?,?)", (note.id, r1_text(note)))
        if summary:
            db.execute("INSERT INTO fts_r3 VALUES (?,?)", (note.id, r3_text(summary)))

    chunk_rows: list[tuple[int, str, str]] = []
    for note in notes:
        for chunk in chunks[note.id]:
            cursor = db.execute(
                "INSERT INTO chunk (note_id, ord, text) VALUES (?,?,?)",
                (note.id, chunk.ordinal, chunk.text),
            )
            chunk_rows.append((cursor.lastrowid, note.id, chunk.text))
            db.execute("INSERT INTO fts_r2 VALUES (?,?,?)", (cursor.lastrowid, note.id, chunk.text))

    entity_rows: set[tuple[str, str, str, str]] = set()
    for note in notes:
        sources: dict[str, set[Entity]] = {
            "r0": extractor.extract(r0_text(note)),
            "r1": extractor.extract(r1_text(note)),
        }
        summary = summaries.get(note.id)
        if summary:
            sources["r3"] = extractor.extract("\n".join(summary.entities))
        for source, found in sources.items():
            entity_rows.update((note.id, source, e.kind.value, e.value) for e in found)
    db.executemany("INSERT INTO entity VALUES (?,?,?,?)", sorted(entity_rows))

    link_rows = resolve_links(notes)
    db.executemany("INSERT INTO link VALUES (?,?,?)", link_rows)
    mark = stage("tables", mark)

    vector_count = 0
    for model in models:
        dimension = MODEL_SPECS[model].dimension
        texts_by_rep: dict[Representation, list[tuple[int, str]]] = {
            Representation.R0_NAME_DESCRIPTION: [(note_num[n.id], r0_text(n)) for n in notes],
            Representation.R1_BODY: [(note_num[n.id], r1_text(n)) for n in notes],
            Representation.R2_CHUNKS: [(cid, text) for cid, _, text in chunk_rows],
            Representation.R3_SUMMARY: [
                (note_num[nid], r3_text(s)) for nid, s in summaries.items()
            ],
        }
        for representation, rows in texts_by_rep.items():
            table = vec_table(model, representation)
            db.execute(
                f"CREATE VIRTUAL TABLE {table} USING vec0("
                f"embedding float[{dimension}] distance_metric=cosine)"
            )
            if not rows:
                continue
            vectors = embed_passages(model, [text for _, text in rows])
            db.executemany(
                f"INSERT INTO {table}(rowid, embedding) VALUES (?, ?)",
                [(rowid, _vec_blob(v)) for (rowid, _), v in zip(rows, vectors)],
            )
            vector_count += len(rows)
        mark = stage(f"embed_{model_key(model)}", mark)

    seconds = time.perf_counter() - started
    info = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "build_seconds": f"{seconds:.1f}",
        "stage_seconds": json.dumps(stages),
        "vocabulary": vocabulary.to_json(),
        "models": json.dumps([m.value for m in models]),
        "haiku_calls": str(usage.calls),
        "haiku_cached": str(usage.cached),
        "haiku_failed": str(usage.failed),
        "haiku_input_tokens": str(usage.input_tokens),
        "haiku_cache_creation_tokens": str(usage.cache_creation_tokens),
        "haiku_cache_read_tokens": str(usage.cache_read_tokens),
        "haiku_output_tokens": str(usage.output_tokens),
        "haiku_cost_usd": f"{usage.cost_usd:.4f}",
        "summary_failures": json.dumps(summary_failures),
        "parse_failures": json.dumps(parse_failures or []),
    }
    db.executemany("INSERT INTO build_info VALUES (?,?)", info.items())
    db.commit()
    db.close()
    tmp_path.replace(out_path)
    return BuildReport(
        notes=len(notes),
        chunks=len(chunk_rows),
        entities=len(entity_rows),
        links=len(link_rows),
        resolved_links=sum(1 for _, _, dst in link_rows if dst),
        vectors=vector_count,
        parse_failures=parse_failures or [],
        summary_failures=summary_failures,
        usage=usage,
        seconds=seconds,
        stage_seconds=stages,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None,
                        help=f"default {INDEX_PATH}, or {SHADOW_INDEX_PATH} with --lexical-only")
    parser.add_argument("--folders", choices=("experiment", "all"), default="experiment",
                        help="experiment: the three corpus folders; all: every memory folder")
    parser.add_argument("--lexical-only", action="store_true",
                        help="no Haiku summaries and no embeddings")
    parser.add_argument(
        "--models", nargs="*", default=[m.value for m in EmbeddingModel],
        choices=[m.value for m in EmbeddingModel],
    )
    args = parser.parse_args(argv)
    out: Path = args.out or (SHADOW_INDEX_PATH if args.lexical_only else INDEX_PATH)
    folders = memory_folders() if args.folders == "all" else CORPUS_FOLDERS
    notes, failures = load_corpus(folders=folders)
    report = build_index(
        notes,
        out,
        [] if args.lexical_only else [EmbeddingModel(m) for m in args.models],
        summariser=no_summaries if args.lexical_only else summarise_many,
        parse_failures=[(str(p), e) for p, e in failures],
    )
    print(json.dumps({
        "index": str(out),
        "folders": len(folders),
        "notes": report.notes,
        "chunks": report.chunks,
        "entities": report.entities,
        "links": report.links,
        "resolved_links": report.resolved_links,
        "vectors": report.vectors,
        "build_seconds": round(report.seconds, 1),
        "stage_seconds": report.stage_seconds,
        "haiku": report.usage.__dict__,
        "parse_failures": report.parse_failures,
        "summary_failures": report.summary_failures,
    }, indent=2))
    return 1 if report.summary_failures or report.parse_failures else 0


if __name__ == "__main__":
    sys.exit(main())
