"""The `mem` entry point and the data behind its lookups and upkeep: search the notes
index, one note with its links and sessions, a ticket or PR across notes and sessions, and
rebuilding the indexes and cards. ccmem.ui.commands parses the command line and draws every
view. Times are New Zealand local time.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from ccmem.local_zone import LOCAL_ZONE

from ccmem import session_index
from ccmem.entities import EntityKind, normalise_repo
from ccmem.lexical import (
    LexicalIndex,
    bm25_scores,
    cue_text,
    entity_scores,
    fts_query,
    lexical_search,
    ranked,
)
from ccmem.notes import NoteParseError, load_corpus, memory_folders, parse_note_text
from ccmem.activity import Activity, log_activity
from ccmem.cards import CARD_CACHE, CARDS_DIR, CardRun, CardSource, CardStatus, card_status, read_card
from ccmem.episodes_store import EPISODES_DIR
from ccmem.paths import (
    DATA_DIR,
    INDEX_PATH,
    PROJECTS_ROOT,
    SHADOW_INDEX_PATH,
    STATE_DIR,
    VECTORS_PATH,
)
from ccmem.redact import redact_text
from ccmem.session_index import Relation
from ccmem.types import Cue, EmbeddingModel, Representation

SEARCH_SESSIONS = 3
SNIPPET_TOKENS = 16
AMBIGUOUS_ROWS = 20
_REPO_PR = re.compile(r"(?:[\w.-]+/)?([\w.-]+)#(\d{1,6})")
RELATION_ORDER: tuple[Relation, ...] = (
    Relation.WROTE, Relation.EDITED, Relation.READ, Relation.MENTIONED, Relation.RECALLED,
)


class SearchRetriever(StrEnum):
    LEXICAL = "lexical"
    BM25 = "bm25"
    ENTITY = "entity"
    HYBRID = "hybrid"


class MemError(Exception):
    """A query the indexes cannot answer: an unknown or ambiguous name, a missing index."""


@dataclass(frozen=True)
class Locations:
    notes_index: Path = SHADOW_INDEX_PATH
    experiment_index: Path = INDEX_PATH
    sessions_index: Path = session_index.SESSIONS_INDEX_PATH
    shadow_log: Path = session_index.SHADOW_LOG
    projects_root: Path = PROJECTS_ROOT
    state_dir: Path = STATE_DIR
    claude_home: Path = Path.home() / ".claude"
    episodes_dir: Path = EPISODES_DIR
    cards_dir: Path = CARDS_DIR
    data_dir: Path = DATA_DIR
    share_dir: Path = Path.home() / ".local" / "share" / "ccmem"
    vectors: Path = VECTORS_PATH
    card_cache: Path = CARD_CACHE


# ------------------------------------------------------------------------------ times


def parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    moment = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def local_iso(ts: str | None) -> str | None:
    """The time as an ISO string in New Zealand local time."""
    moment = parse_ts(ts)
    return moment.astimezone(LOCAL_ZONE).isoformat(timespec="seconds") if moment else None


# ----------------------------------------------------------------------------- results


@dataclass
class SessionLink:
    session_id: str
    relations: list[str]
    counts: dict[str, int]
    first: str | None
    last: str | None
    title: str | None
    cwd: str | None
    prompts: int | None
    tool_calls: int | None
    transcript_path: str | None
    transcript_exists: bool
    is_subagent: bool
    parent_session_id: str | None
    indexed: bool
    """False when the session is only known from the shadow log, not a transcript."""


@dataclass
class SearchHit:
    rank: int
    note_id: str
    score: float
    folder: str
    description: str
    snippet: str
    entity_hits: list[str]
    sessions: list[SessionLink]
    session_count: int


@dataclass
class SearchResult:
    query: str
    retriever: str
    hits: list[SearchHit]
    notices: list[str]


@dataclass
class NoteDetail:
    note_id: str
    path: str
    exists: bool
    name: str
    description: str
    kind: str
    as_of: str
    modified: str | None
    links: list[str]
    backlinks: list[str]
    entities: dict[str, list[str]]
    sessions: list[SessionLink]
    body: str


@dataclass
class EntityNote:
    note_id: str
    description: str


@dataclass
class EntitySessionRow:
    session_id: str
    sources: list[str]
    count: int
    first: str | None
    last: str | None
    title: str | None
    cwd: str | None
    is_subagent: bool
    parent_session_id: str | None


@dataclass
class EntityResult:
    kind: str
    value: str
    notes: list[EntityNote]
    sessions: list[EntitySessionRow]


@dataclass
class IndexRun:
    target: str
    seconds: float
    counts: dict[str, Any]


# ------------------------------------------------------------------------------ stores


def open_read_only(path: Path, what: str, hint: str) -> sqlite3.Connection:
    if not path.is_file():
        raise MemError(f"{what} not found at {path}; {hint}")
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


@dataclass
class Stores:
    locations: Locations
    _notes: LexicalIndex | None = None
    _sessions: sqlite3.Connection | None = None

    @property
    def notes(self) -> LexicalIndex:
        if self._notes is None:
            if not self.locations.notes_index.is_file():
                raise MemError(f"notes index not found at {self.locations.notes_index}; "
                               "run `mem index --notes`")
            self._notes = LexicalIndex.open_read_only(self.locations.notes_index)
        return self._notes

    @property
    def sessions(self) -> sqlite3.Connection:
        if self._sessions is None:
            self._sessions = open_read_only(self.locations.sessions_index, "session index",
                                            "run `mem index --sessions`")
        return self._sessions

    def has_sessions(self) -> bool:
        return self.locations.sessions_index.is_file()


def _note_row(stores: Stores, note_id: str) -> tuple[str, str, str, str, str, str, str] | None:
    """(folder, path, name, description, kind, as_of, body) of a note in the notes index."""
    return stores.notes.db.execute(
        "SELECT folder, path, name, description, kind, as_of, body FROM note WHERE id = ?",
        (note_id,),
    ).fetchone()


def resolve_note(stores: Stores, query: str) -> str:
    """Note id for a note id, a filename with or without .md, or a frontmatter name;
    then for a unique filename containing the query. Notes only known from sessions
    (since deleted) resolve by their id or filename too."""
    query = query.strip()
    if "/memory/" in query and not query.startswith("-"):
        query = f"-{query}"
    filename = query if query.endswith(".md") else f"{query}.md"
    db = stores.notes.db
    ids: set[str] = {row[0] for row in db.execute(
        "SELECT id FROM note WHERE id = ? OR filename = ? OR name = ?",
        (query, filename, query),
    )}
    if not ids and stores.has_sessions():
        ids = {row[0] for row in stores.sessions.execute(
            "SELECT DISTINCT note_id FROM note_session WHERE note_id = ? OR note_id LIKE ?",
            (query, f"%/memory/{filename}"),
        )}
    if not ids:
        ids = {row[0] for row in db.execute(
            "SELECT id FROM note WHERE filename LIKE ?", (f"%{query.removesuffix('.md')}%",))}
    if not ids:
        raise MemError(f"no note matches {query!r}")
    if len(ids) > 1:
        listing = "\n  ".join(sorted(ids)[:AMBIGUOUS_ROWS])
        more = f"\n  ... {len(ids) - AMBIGUOUS_ROWS} more" if len(ids) > AMBIGUOUS_ROWS else ""
        raise MemError(f"{query!r} matches {len(ids)} notes; give the note id:\n  {listing}{more}")
    return ids.pop()


def session_links(stores: Stores, note_id: str) -> list[SessionLink]:
    """Sessions linked to the note, most recent first."""
    if not stores.has_sessions():
        return []
    rows = stores.sessions.execute(
        "SELECT ns.session_id, ns.relation, ns.first_ts, ns.last_ts, ns.count, s.title, s.cwd, "
        "s.prompts, s.tool_calls, s.transcript_path, s.is_subagent, s.parent_session_id, "
        "s.session_id IS NOT NULL "
        "FROM note_session ns LEFT JOIN session s ON s.session_id = ns.session_id "
        "WHERE ns.note_id = ?", (note_id,),
    ).fetchall()
    links: dict[str, SessionLink] = {}
    for (session_id, relation, first_ts, last_ts, count, title, cwd, prompts, tool_calls,
         transcript, is_subagent, parent, indexed) in rows:
        link = links.get(session_id)
        if link is None:
            link = links[session_id] = SessionLink(
                session_id=session_id, relations=[], counts={}, first=first_ts, last=last_ts,
                title=title, cwd=cwd, prompts=prompts, tool_calls=tool_calls,
                transcript_path=transcript,
                transcript_exists=bool(transcript and Path(transcript).is_file()),
                is_subagent=bool(is_subagent), parent_session_id=parent, indexed=bool(indexed),
            )
        link.relations.append(relation)
        link.counts[relation] = count
        if first_ts and (link.first is None or first_ts < link.first):
            link.first = first_ts
        if last_ts and (link.last is None or last_ts > link.last):
            link.last = last_ts
    for link in links.values():
        link.relations.sort(key=lambda r: RELATION_ORDER.index(Relation(r)))
        link.first, link.last = local_iso(link.first), local_iso(link.last)
    return sorted(links.values(), key=lambda link: link.last or "", reverse=True)


# ------------------------------------------------------------------------------ search


def top_sessions(links: list[SessionLink]) -> list[SessionLink]:
    """The SEARCH_SESSIONS most recent sessions, those that wrote, edited, read or
    mentioned the note ahead of those where it was only recalled."""
    only_recalled = [link.relations == [Relation.RECALLED.value] for link in links]
    ordered = sorted(range(len(links)), key=lambda i: only_recalled[i])
    return [links[i] for i in ordered[:SEARCH_SESSIONS]]


def snippet(stores: Stores, note_id: str, query: str, entity_hits: Sequence[str],
            fallback: str) -> str:
    """The best matching chunk of the note around the query terms, or the first line
    naming a matched entity, or the fallback."""
    match = fts_query(cue_text(Cue(prompt=query)))
    db = stores.notes.db
    if match:
        row = db.execute(
            f"SELECT snippet(fts_r2, 2, '[', ']', '...', {SNIPPET_TOKENS}) FROM fts_r2 "
            "WHERE fts_r2 MATCH ? AND note_id = ? ORDER BY bm25(fts_r2) LIMIT 1",
            (match, note_id),
        ).fetchone()
        if row:
            return " ".join(row[0].split())
    row = _note_row(stores, note_id)
    body = row[6] if row else ""
    for hit in entity_hits:
        value = hit.split(":", 1)[-1].lstrip("~")
        for line in body.splitlines():
            if value and value in line:
                return " ".join(line.split())[:200]
    return fallback


def _scored_note_ids(stores: Stores, query: str, retriever: SearchRetriever,
                     model: EmbeddingModel, limit: int
                     ) -> tuple[list[tuple[str, float, list[str]]], list[str]]:
    """(note_id, score, entity hits) best first, and notices about the index searched."""
    notices: list[str] = []
    index = stores.notes
    text = cue_text(Cue(prompt=query))
    match retriever:
        case SearchRetriever.LEXICAL:
            hits = lexical_search(index, Cue(prompt=query), Representation.R1_BODY, limit)
            return [(h.note_id, h.score, list(h.entity_hits)) for h in hits], notices
        case SearchRetriever.BM25:
            scores = bm25_scores(index, text, Representation.R1_BODY)
        case SearchRetriever.ENTITY:
            scores = entity_scores(index, text, Representation.R1_BODY)
        case SearchRetriever.HYBRID:
            return _hybrid(stores, query, model, limit)
    return [(h.note_id, h.score, []) for h in ranked(scores, limit)], notices


def _hybrid(stores: Stores, query: str, model: EmbeddingModel, limit: int
            ) -> tuple[list[tuple[str, float, list[str]]], list[str]]:
    from ccmem import search  # loads numpy, sqlite-vec and the embedding model

    path = stores.locations.experiment_index
    if not path.is_file():
        raise MemError(f"hybrid needs the experiment index at {path}; "
                       "build it with `python -m ccmem.build`")
    search.open_index(path)
    db = open_read_only(path, "experiment index", "")
    models = json.loads(dict(db.execute("SELECT key, value FROM build_info"))["models"])
    indexed = {row[0] for row in db.execute("SELECT id FROM note")}
    folders = sorted({row[0] for row in db.execute("SELECT DISTINCT folder FROM note")})
    db.close()
    if model.value not in models:
        raise MemError(f"{path} has no {model.value} embeddings; it has {', '.join(models)}")
    all_notes = {row[0] for row in stores.notes.db.execute("SELECT id FROM note")}
    missing = all_notes - indexed
    notices = [f"hybrid searches {path.name} ({len(indexed)} notes in {len(folders)} folders: "
               f"{', '.join(f.removesuffix('/memory') for f in folders)}); "
               f"{len(missing)} notes in the notes index are not in it"]
    hits = search.search(Cue(prompt=query), search.Retriever.HYBRID,
                         Representation.R2_CHUNKS, model, k=limit)
    return [(h.note_id, h.score, []) for h in hits], notices


def folder_key(folder: str) -> str:
    """`<project>/memory` for a project folder given with or without its leading dash or
    its /memory suffix."""
    name = folder.strip().removesuffix("/").removesuffix("/memory")
    return f"{name if name.startswith('-') else '-' + name}/memory"


def run_search(stores: Stores, query: str, k: int, folder: str | None,
               retriever: SearchRetriever, model: EmbeddingModel) -> SearchResult:
    (note_count,) = stores.notes.db.execute("SELECT count(*) FROM note").fetchone()
    scored, notices = _scored_note_ids(stores, query, retriever, model, max(note_count, k))
    if folder:
        wanted = folder_key(folder)
        scored = [s for s in scored if s[0].startswith(wanted + "/")]
        if retriever == SearchRetriever.HYBRID and not scored:
            notices.append(f"no hybrid hits in {wanted}; it may not be in the experiment index")
    hits: list[SearchHit] = []
    for rank, (note_id, score, entity_hits) in enumerate(scored[:k], start=1):
        row = _note_row(stores, note_id)
        description = row[3] if row else ""
        if row is None:
            notices.append(f"{note_id} is not in the notes index")
        links = session_links(stores, note_id)
        hits.append(SearchHit(
            rank=rank, note_id=note_id, score=round(score, 4),
            folder=note_id.rsplit("/memory/", 1)[0], description=description,
            snippet=snippet(stores, note_id, query, entity_hits, description),
            entity_hits=entity_hits, sessions=top_sessions(links), session_count=len(links),
        ))
    if not stores.has_sessions():
        notices.append("no session index; run `mem index --sessions` to see sessions")
    return SearchResult(query=query, retriever=retriever.value, hits=hits, notices=notices)


# -------------------------------------------------------------------------------- note


def note_detail(stores: Stores, query: str) -> NoteDetail:
    note_id = resolve_note(stores, query)
    path = stores.locations.projects_root / note_id
    row = _note_row(stores, note_id)
    links: list[str] = []
    if path.is_file():
        try:
            note = parse_note_text(path.read_text(encoding="utf-8"),
                                   note_id.rsplit("/", 1)[0], path)
        except NoteParseError as error:
            raise MemError(str(error)) from error
        name, description, kind, as_of = note.name, note.description, note.kind, note.as_of
        body = note.body
        links = list(note.links)
        modified = datetime.fromtimestamp(path.stat().st_mtime, LOCAL_ZONE).isoformat(
            timespec="seconds")
    elif row:
        _, _, name, description, kind, as_of, body = row
        modified = None
    else:
        name, description, kind, as_of, body, modified = Path(note_id).stem, "", "", "", "", None
    db = stores.notes.db
    if row and not links:
        links = [r[0] for r in db.execute(
            "SELECT dst_name FROM link WHERE src_note_id = ?", (note_id,))]
    backlinks = sorted({r[0] for r in db.execute(
        "SELECT src_note_id FROM link WHERE dst_note_id = ? AND src_note_id != ?",
        (note_id, note_id))})
    entities: dict[str, list[str]] = defaultdict(list)
    for kind_value, value in db.execute(
        "SELECT kind, value FROM entity WHERE note_id = ? AND source = 'r1' ORDER BY kind, value",
        (note_id,),
    ):
        entities[kind_value].append(value)
    return NoteDetail(
        note_id=note_id, path=str(path), exists=path.is_file(),
        name=redact_text(name).text, description=redact_text(description).text, kind=kind,
        as_of=as_of, modified=modified, links=[redact_text(link).text for link in links],
        backlinks=backlinks, entities=dict(entities), sessions=session_links(stores, note_id),
        body=redact_text(body).text,
    )


# ----------------------------------------------------------------------------- session


# ------------------------------------------------------------------------------ entity


def parse_entity(stores: Stores, text: str) -> tuple[str, str]:
    """(kind, value) of the ticket id or PR ref in the text; a repo-qualified PR wins."""
    qualified = _REPO_PR.fullmatch(text.strip())
    if qualified:
        return EntityKind.PR.value, f"{normalise_repo(qualified.group(1))}#{int(qualified.group(2))}"
    found = [e for e in stores.notes.extractor.extract(text)
             if e.kind in session_index.ENTITY_KINDS]
    if not found:
        raise MemError(f"{text!r} is not a ticket id (INV-1234) or PR ref (#711, repo#711)")
    found.sort(key=lambda e: (e.kind != EntityKind.TICKET, e.value.startswith("#"), e.value))
    return found[0].kind.value, found[0].value


def entity_result(stores: Stores, text: str) -> EntityResult:
    kind, value = parse_entity(stores, text)
    notes = [EntityNote(note_id=n, description=d) for n, d in stores.notes.db.execute(
        "SELECT e.note_id, n.description FROM entity e JOIN note n ON n.id = e.note_id "
        "WHERE e.source = 'r1' AND e.kind = ? AND e.value = ? ORDER BY e.note_id", (kind, value))]
    sessions: list[EntitySessionRow] = []
    if stores.has_sessions():
        for sid, sources, count, first_ts, last_ts, title, cwd, is_subagent, parent in \
                stores.sessions.execute(
                    "SELECT es.session_id, group_concat(es.source), sum(es.count), "
                    "min(es.first_ts), max(es.last_ts), s.title, s.cwd, s.is_subagent, "
                    "s.parent_session_id FROM entity_session es "
                    "JOIN session s ON s.session_id = es.session_id "
                    "WHERE es.kind = ? AND es.value = ? GROUP BY es.session_id "
                    "ORDER BY max(es.last_ts) DESC", (kind, value)):
            sessions.append(EntitySessionRow(
                session_id=sid, sources=sorted(sources.split(",")), count=count,
                first=local_iso(first_ts), last=local_iso(last_ts), title=title, cwd=cwd,
                is_subagent=bool(is_subagent), parent_session_id=parent))
    return EntityResult(kind=kind, value=value, notes=notes, sessions=sessions)


# ------------------------------------------------------------------------------ recent


# ------------------------------------------------------------------------------- index


def build_notes_index(locations: Locations) -> IndexRun:
    from ccmem.build import build_index, no_summaries  # loads numpy and sqlite-vec
    from ccmem.episodes import episode_notes

    started = time.perf_counter()
    folders = memory_folders(locations.projects_root)
    corpus, failures = load_corpus(root=locations.projects_root, folders=folders)
    summaries = episode_notes(locations.episodes_dir)
    report = build_index(corpus + summaries, locations.notes_index, [], summariser=no_summaries,
                         parse_failures=[(str(p), e) for p, e in failures])
    return IndexRun(target="notes", seconds=round(time.perf_counter() - started, 2),
                    counts={"folders": len(folders), "memory_notes": len(corpus),
                            "summary_documents": len(summaries), "chunks": report.chunks,
                            "entities": report.entities, "links": report.links,
                            "parse_failures": report.parse_failures})


def build_session_list(locations: Locations) -> IndexRun:
    started = time.perf_counter()
    report = session_index.build(
        projects_root=locations.projects_root, out_path=locations.sessions_index,
        shadow_log=locations.shadow_log, notes_index=locations.notes_index)
    counts = asdict(report)
    counts.pop("seconds")
    return IndexRun(target="sessions", seconds=round(time.perf_counter() - started, 2),
                    counts=counts)


def note_card_sources(locations: Locations) -> list[CardSource]:
    corpus, _ = load_corpus(root=locations.projects_root,
                            folders=memory_folders(locations.projects_root))
    return [CardSource(note_id=note.id, path=note.path, name=note.name,
                       description=note.description) for note in corpus]


def run_cards(locations: Locations, reason: str) -> CardRun:
    """Write cards for memory notes that are new or changed, logging the run (counts, cost,
    failures) or its crash to the activity log."""
    from ccmem.cards import write_cards

    log = locations.state_dir / "activity.jsonl"
    try:
        run = write_cards(note_card_sources(locations), locations.cards_dir,
                          locations.card_cache)
    except Exception as error:
        log_activity(Activity.CARDS_WRITTEN, log=log, reason=reason, status="failed",
                     error=f"{type(error).__name__}: {error}")
        raise
    log_activity(Activity.CARDS_WRITTEN, log=log, reason=reason,
                 status="failed" if run.failures else "done", notes=run.notes,
                 written=run.written, unchanged=run.unchanged, removed=run.removed,
                 failed=len(run.failures), cost_usd=run.cost_usd, seconds=run.seconds,
                 failures=[f"{note_id}: {error}" for note_id, error in run.failures.items()])
    if run.written or run.removed:
        refresh_vectors(locations, f"cards written ({reason})")
    return run


def run_index(locations: Locations, notes: bool, sessions: bool,
              reason: str = "by hand") -> list[IndexRun]:
    """Rebuild the chosen indexes, logging each build or failure to the activity log."""
    builders = []
    if notes:
        builders.append(("notes", build_notes_index))
    if sessions:
        builders.append(("sessions", build_session_list))
    runs: list[IndexRun] = []
    for target, builder in builders:
        try:
            run = builder(locations)
        except Exception as error:
            log_activity(Activity.INDEX_FAILED, log=locations.state_dir / "activity.jsonl",
                         target=target, reason=reason,
                         error=f"{type(error).__name__}: {error}")
            raise
        log_activity(Activity.INDEX_BUILT, log=locations.state_dir / "activity.jsonl",
                     target=target, reason=reason, seconds=run.seconds, **run.counts)
        runs.append(run)
        if target == "notes":
            refresh_vectors(locations, f"notes index rebuilt ({reason})")
    return runs


VECTOR_REFRESH_TIMEOUT_SECONDS = 900.0


def refresh_vectors(locations: Locations, reason: str) -> dict[str, Any] | None:
    """Ask the meaning service to embed new or changed units and reload its vectors, and
    wait for it. The service logs the build; when it does not answer, the failure is logged
    here and None returned."""
    from ccmem.meaning import MeaningDown, request, socket_path

    try:
        return request({"op": "refresh", "reason": reason}, VECTOR_REFRESH_TIMEOUT_SECONDS,
                       path=socket_path(locations.state_dir))
    except MeaningDown as error:
        log_activity(Activity.VECTORS_FAILED, log=locations.state_dir / "activity.jsonl",
                     reason=reason, error=f"meaning search down: {error}")
        return None


@dataclass
class NoteCard:
    note_id: str
    status: str
    card: str | None
    check: str | None


@dataclass
class CardsResult:
    run: CardRun
    cards: list[NoteCard]
    """Every note with its card status; with --all also its card text."""
    show_text: bool


def cards_result(locations: Locations, show_text: bool, reason: str) -> CardsResult:
    run = run_cards(locations, reason)
    listed = []
    for source in note_card_sources(locations):
        card = read_card(locations.cards_dir, source.note_id)
        status = card_status(card, source.path.read_text(encoding="utf-8"))
        listed.append(NoteCard(
            note_id=source.note_id, status=status.value,
            card=card.card if card and show_text else None,
            check=card.check if card and show_text else None))
    return CardsResult(run=run, cards=listed, show_text=show_text)


def render_cards(result: CardsResult) -> str:
    run = result.run
    lines = [f"{run.notes} memory notes: {run.written} cards written, {run.unchanged} "
             f"unchanged, {run.removed} removed, {len(run.failures)} failed; "
             f"{run.model_calls} model calls, {run.cached} from cache, ${run.cost_usd:.3f}, "
             f"{run.seconds} s"]
    lines += [f"  FAILED {note_id}: {error}" for note_id, error in run.failures.items()]
    lacking = [c for c in result.cards if c.status != CardStatus.CURRENT]
    if lacking:
        lines += ["", f"NO CURRENT CARD ({len(lacking)}; the hook pastes their description)"]
        lines += [f"  {c.note_id} ({'no card' if c.status == CardStatus.MISSING else 'note changed since its card'})"
                  for c in lacking]
    if result.show_text:
        for c in result.cards:
            if c.card is None:
                continue
            lines += ["", c.note_id, f"  {c.card}"]
            if c.check:
                lines.append(f"  Check: {c.check}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------ render


def render_index(runs: list[IndexRun]) -> str:
    lines = []
    for run in runs:
        lines.append(f"{run.target}: {run.seconds:.1f} s")
        lines += [f"  {key}: {value}" for key, value in run.counts.items()]
    return "\n".join(lines)


# --------------------------------------------------------------------------------- cli


def status_locations(locations: Locations):
    from ccmem.status import StatusLocations

    return StatusLocations(
        state_dir=locations.state_dir, claude_home=locations.claude_home,
        projects_root=locations.projects_root, episodes_dir=locations.episodes_dir,
        notes_index=locations.notes_index, sessions_index=locations.sessions_index,
        recall_log=locations.shadow_log, cards_dir=locations.cards_dir,
        repeats=locations.data_dir / "repeats.json")


def main() -> int:
    from ccmem.ui.commands import main as run_command

    return run_command()


if __name__ == "__main__":
    sys.exit(main())
