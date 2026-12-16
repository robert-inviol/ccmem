"""Index of Claude Code sessions and the memory notes each one touched.

    .venv/bin/python -m ccmem.session_index [--workers 3]

Scans every transcript under PROJECTS_ROOT (`<project>/<session>.jsonl` and the
subagent transcripts under `<project>/<session>/subagents/`) read only, and writes
SESSIONS_INDEX_PATH, a file of its own so a rebuild of the note indexes leaves it alone.
A transcript whose size and mtime match the last build is not read again.

Tables:
- transcript: one row per scanned file with its size and mtime.
- session: one row per transcript (a subagent transcript is a session whose parent is
  the session that started it).
- note_session: which notes a session touched and how (Relation), with the first and
  last time and a count. WROTE, EDITED and READ come from tool calls in the transcript;
  RECALLED from the shadow-mode hook log; MENTIONED from a ticket id or PR ref in a user
  prompt that at most DISTINCTIVE_MAX_NOTES notes contain.
- entity_session: ticket ids and PR refs per session and source (EntitySource).

Every string stored passes through redact_text.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from ccmem.entities import EntityExtractor, EntityKind, Vocabulary
from ccmem.hook import SHADOW_LOG
from ccmem.paths import DATA_DIR, MEMORY_INDEX_FILENAME, PROJECTS_ROOT, SHADOW_INDEX_PATH, note_id_for
from ccmem.prompts import human_text
from ccmem.redact import redact_text
from ccmem.tool_events import summarise_tool_use

SESSIONS_INDEX_PATH = Path(os.environ.get("CCM_SESSIONS_INDEX", DATA_DIR / "sessions.sqlite"))
MAX_WORKERS = 3
FIRST_PROMPT_CHARS = 200
PROMPT_ENTITY_CHARS = 20_000
"""Entities are read from the first this many characters of a prompt."""
DISTINCTIVE_MAX_NOTES = 3
"""A ticket id or PR ref in at most this many notes links a prompt naming it to them."""
SUBAGENTS_DIR = "subagents"
SUBAGENT_GLOB = "agent-*.jsonl"
SCAN_VERSION = "1"
"""Stored with each build; a build under a different version rescans every transcript."""

ENTITY_KINDS: tuple[EntityKind, ...] = (EntityKind.TICKET, EntityKind.PR)


class Relation(StrEnum):
    WROTE = "wrote"
    EDITED = "edited"
    READ = "read"
    RECALLED = "recalled"
    MENTIONED = "mentioned"


TRANSCRIPT_RELATIONS: tuple[Relation, ...] = (Relation.WROTE, Relation.EDITED, Relation.READ)
DERIVED_RELATIONS: tuple[Relation, ...] = (Relation.RECALLED, Relation.MENTIONED)


class EntitySource(StrEnum):
    PROMPT = "prompt"
    TOOL = "tool"
    TITLE = "title"
    PR_LINK = "pr_link"


SCHEMA = """
CREATE TABLE IF NOT EXISTS transcript (
    path TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    session_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session (
    session_id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    cwd TEXT,
    git_branch TEXT,
    title TEXT,
    ai_title TEXT,
    first_ts TEXT,
    last_ts TEXT,
    first_prompt TEXT,
    prompts INTEGER NOT NULL,
    tool_calls INTEGER NOT NULL,
    transcript_path TEXT NOT NULL,
    is_subagent INTEGER NOT NULL,
    parent_session_id TEXT
);
CREATE INDEX IF NOT EXISTS session_last ON session(last_ts);
CREATE INDEX IF NOT EXISTS session_parent ON session(parent_session_id);
CREATE TABLE IF NOT EXISTS note_session (
    note_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    first_ts TEXT,
    last_ts TEXT,
    count INTEGER NOT NULL,
    PRIMARY KEY (note_id, session_id, relation)
);
CREATE INDEX IF NOT EXISTS note_session_session ON note_session(session_id);
CREATE TABLE IF NOT EXISTS entity_session (
    kind TEXT NOT NULL,
    value TEXT NOT NULL,
    session_id TEXT NOT NULL,
    source TEXT NOT NULL,
    first_ts TEXT,
    last_ts TEXT,
    count INTEGER NOT NULL,
    PRIMARY KEY (kind, value, session_id, source)
);
CREATE INDEX IF NOT EXISTS entity_session_session ON entity_session(session_id);
CREATE TABLE IF NOT EXISTS build_info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

_NOTE_REF = re.compile(r"(?:^|(?<=[/\s'\"=:]))(-[\w.-]+)/memory/([\w.-]+\.md)(?![\w.*?-])")
_NOTE_PATH = re.compile(r"/(-[^/]+)/memory/([^/]+\.md)$")
_CD_MEMORY_DIR = re.compile(r"\bcd\s+['\"]?[^\s'\";&|]*?(-[\w.-]+)/memory/?['\"]?(?=[\s;&|]|$)")
_BARE_NOTE = re.compile(r"(?<![\w./*?-])([\w-][\w.-]*\.md)(?![\w.*?-])")
_INTERRUPTED = "[Request interrupted"

# The scan parses only lines that can hold a prompt, a tool call, a title or a PR link.
_SKIP_PREFIXES: tuple[bytes, ...] = (
    b'{"type":"api-request', b'{"type":"file-history', b'{"type":"session-owner"',
    b'{"type":"permission-mode"', b'{"type":"mode"', b'{"type":"atis-latch"',
    b'{"type":"agent-name"', b'{"type":"last-prompt"', b'{"type":"tools-used"',
    b'{"type":"queue-operation"',
)
_SKIP_MARKERS: tuple[bytes, ...] = (b'"type":"tool_result"', b'"type":"attachment"')


# ---------------------------------------------------------------------------- scanning


@dataclass(frozen=True)
class TranscriptFile:
    path: Path
    project: str
    session_id: str
    parent_session_id: str | None
    size: int
    mtime_ns: int


@dataclass
class Span:
    """First and last time of something seen count times."""

    first_ts: str | None = None
    last_ts: str | None = None
    count: int = 0

    def see(self, ts: str | None) -> None:
        self.merge(ts, ts, 1)

    def merge(self, first_ts: str | None, last_ts: str | None, count: int) -> None:
        self.count += count
        if first_ts and (self.first_ts is None or first_ts < self.first_ts):
            self.first_ts = first_ts
        if last_ts and (self.last_ts is None or last_ts > self.last_ts):
            self.last_ts = last_ts


@dataclass
class TranscriptScan:
    file: TranscriptFile
    cwd: str | None = None
    git_branch: str | None = None
    custom_title: str | None = None
    ai_title: str | None = None
    first_ts: str | None = None
    last_ts: str | None = None
    first_prompt: str | None = None
    prompts: int = 0
    tool_calls: int = 0
    notes: dict[tuple[str, Relation], Span] = field(default_factory=dict)
    entities: dict[tuple[str, str, EntitySource], Span] = field(default_factory=dict)

    def touch(self, note_id: str, relation: Relation, ts: str | None) -> None:
        self.notes.setdefault((note_id, relation), Span()).see(ts)

    def mention(self, kind: str, value: str, source: EntitySource, ts: str | None) -> None:
        self.entities.setdefault((kind, value, source), Span()).see(ts)


def transcript_paths(root: Path) -> Iterator[tuple[Path, str, str | None]]:
    """(path, project, parent session id) of main transcripts `<project>/<session>.jsonl`
    and of subagent transcripts anywhere under `<project>/<session>/subagents/`."""
    for project_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(project_dir.glob("*.jsonl")):
            yield path, project_dir.name, None
        for path in sorted(project_dir.glob(f"*/{SUBAGENTS_DIR}/**/{SUBAGENT_GLOB}")):
            yield path, project_dir.name, path.relative_to(project_dir).parts[0]


def transcript_files(root: Path) -> tuple[list[TranscriptFile], list[Path]]:
    """Readable transcripts, one per session id (the largest when a subagent id appears
    under two sessions), and the paths of those this user cannot read."""
    by_session: dict[str, TranscriptFile] = {}
    unreadable: list[Path] = []
    for path, project, parent in transcript_paths(root):
        if not os.access(path, os.R_OK):
            unreadable.append(path)
            continue
        file = _transcript_file(path, project, path.stem, parent)
        kept = by_session.get(file.session_id)
        if kept is None or file.size > kept.size:
            by_session[file.session_id] = file
    return list(by_session.values()), unreadable


def _transcript_file(path: Path, project: str, session_id: str,
                     parent: str | None) -> TranscriptFile:
    stat = path.stat()
    return TranscriptFile(path=path, project=project, session_id=session_id,
                          parent_session_id=parent, size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def note_from_path(file_path: str) -> str | None:
    """Note id of a path to a memory note in any projects root, None otherwise."""
    match = _NOTE_PATH.search(file_path)
    if not match or match.group(2) == MEMORY_INDEX_FILENAME:
        return None
    return note_id_for(f"{match.group(1)}/memory", match.group(2))


def notes_in_command(command: str, known_notes: frozenset[str]) -> list[str]:
    """Notes in known_notes that a shell command names: by a path ending in
    <folder>/memory/<note>.md, or by a bare <note>.md after `cd` into a memory folder."""
    found = [note_id_for(f"{folder}/memory", filename)
             for folder, filename in _NOTE_REF.findall(command)]
    for folder in _CD_MEMORY_DIR.findall(command):
        found += [note_id_for(f"{folder}/memory", filename)
                  for filename in _BARE_NOTE.findall(command)]
    return [note_id for note_id in dict.fromkeys(found) if note_id in known_notes]


def tool_relations(name: str, tool_input: dict[str, Any],
                   known_notes: frozenset[str]) -> list[tuple[str, Relation]]:
    """The notes a tool call wrote, edited or read."""
    match name:
        case "Write":
            note_id = note_from_path(str(tool_input.get("file_path", "")))
            return [(note_id, Relation.WROTE)] if note_id else []
        case "Edit" | "MultiEdit":
            note_id = note_from_path(str(tool_input.get("file_path", "")))
            return [(note_id, Relation.EDITED)] if note_id else []
        case "Read" | "Grep" | "Glob":
            candidates = [tool_input.get("file_path"), tool_input.get("path")]
            note_ids = [note_from_path(c) for c in candidates if isinstance(c, str)]
            return [(n, Relation.READ) for n in dict.fromkeys(note_ids) if n]
        case "Bash":
            command = str(tool_input.get("command", ""))
            return [(n, Relation.READ) for n in notes_in_command(command, known_notes)]
        case _:
            return []


def prompt_text(record: dict[str, Any]) -> str | None:
    """The text the user typed in a user record, None for tool results, meta records,
    interruptions and prompts that are only harness text."""
    if record.get("isMeta") or "toolUseResult" in record:
        return None
    content = record.get("message", {}).get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            return None
        text = "\n".join(b.get("text", "") for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    else:
        return None
    if text.lstrip().startswith(_INTERRUPTED):
        return None
    return human_text(text) or None


def _strong_entities(extractor: EntityExtractor, text: str) -> set[tuple[str, str]]:
    return {(e.kind.value, e.value) for e in extractor.extract(text) if e.kind in ENTITY_KINDS}


def scan_transcript(file: TranscriptFile, extractor: EntityExtractor,
                    known_notes: frozenset[str]) -> TranscriptScan:
    scan = TranscriptScan(file=file)
    with file.path.open("rb") as handle:
        for line in handle:
            if line.startswith(_SKIP_PREFIXES) or any(m in line for m in _SKIP_MARKERS):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a transcript being written can end in a partial line
            _scan_record(scan, record, extractor, known_notes)
    return scan


def _scan_record(scan: TranscriptScan, record: dict[str, Any], extractor: EntityExtractor,
                 known_notes: frozenset[str]) -> None:
    kind = record.get("type")
    ts = record.get("timestamp")
    if isinstance(ts, str):
        if scan.first_ts is None or ts < scan.first_ts:
            scan.first_ts = ts
        if scan.last_ts is None or ts > scan.last_ts:
            scan.last_ts = ts
    else:
        ts = None
    if record.get("cwd") and scan.cwd is None:
        scan.cwd = record["cwd"]
    if record.get("gitBranch"):
        scan.git_branch = record["gitBranch"]
    match kind:
        case "ai-title":
            scan.ai_title = record.get("aiTitle") or scan.ai_title
        case "custom-title":
            scan.custom_title = record.get("customTitle") or scan.custom_title
        case "pr-link":
            number, repo = record.get("prNumber"), record.get("prRepository") or ""
            if isinstance(number, int):
                scan.mention(EntityKind.PR.value, f"#{number}", EntitySource.PR_LINK, ts)
                if repo:
                    name = repo.rsplit("/", 1)[-1].lower()
                    scan.mention(EntityKind.PR.value, f"{name}#{number}", EntitySource.PR_LINK, ts)
        case "user":
            text = prompt_text(record)
            if text is None:
                return
            scan.prompts += 1
            if scan.first_prompt is None:
                scan.first_prompt = text[:FIRST_PROMPT_CHARS * 4]
            for entity_kind, value in _strong_entities(extractor, text[:PROMPT_ENTITY_CHARS]):
                scan.mention(entity_kind, value, EntitySource.PROMPT, ts)
        case "assistant":
            content = record.get("message", {}).get("content")
            if not isinstance(content, list):
                return
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                scan.tool_calls += 1
                name = str(block.get("name", ""))
                tool_input = block.get("input") if isinstance(block.get("input"), dict) else {}
                for note_id, relation in tool_relations(name, tool_input, known_notes):
                    scan.touch(note_id, relation, ts)
                line = summarise_tool_use(name, tool_input)
                for entity_kind, value in _strong_entities(extractor, line):
                    scan.mention(entity_kind, value, EntitySource.TOOL, ts)


def subagent_description(file: TranscriptFile) -> str | None:
    meta = file.path.with_suffix(".meta.json")
    if not meta.is_file():
        return None
    description = json.loads(meta.read_text()).get("description")
    return description if isinstance(description, str) else None


# Worker processes receive the extractor and note set once, through the initializer.
_worker_extractor: EntityExtractor | None = None
_worker_notes: frozenset[str] = frozenset()


def _init_worker(vocabulary_json: str | None, known_notes: frozenset[str]) -> None:
    global _worker_extractor, _worker_notes
    vocabulary = Vocabulary.from_json(vocabulary_json) if vocabulary_json else Vocabulary()
    _worker_extractor = EntityExtractor(vocabulary)
    _worker_notes = known_notes


def _scan_in_worker(file: TranscriptFile) -> TranscriptScan:
    assert _worker_extractor is not None
    return scan_transcript(file, _worker_extractor, _worker_notes)


# ---------------------------------------------------------------------------- storing


def _redacted(text: str | None) -> str | None:
    return redact_text(text).text if text else text


def stored_path(path: Path) -> str:
    return redact_text(str(path)).text


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def _delete_session(db: sqlite3.Connection, session_id: str) -> None:
    db.execute("DELETE FROM session WHERE session_id = ?", (session_id,))
    db.execute("DELETE FROM note_session WHERE session_id = ?", (session_id,))
    db.execute("DELETE FROM entity_session WHERE session_id = ?", (session_id,))


def store_scan(db: sqlite3.Connection, scan: TranscriptScan) -> None:
    file = scan.file
    _delete_session(db, file.session_id)
    title = scan.custom_title or scan.ai_title
    if file.parent_session_id:
        title = subagent_description(file) or title
    first_prompt = _redacted(scan.first_prompt)
    db.execute(
        "INSERT INTO session VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (file.session_id, file.project, _redacted(scan.cwd), _redacted(scan.git_branch),
         _redacted(title), _redacted(scan.ai_title), scan.first_ts, scan.last_ts,
         first_prompt[:FIRST_PROMPT_CHARS] if first_prompt else None, scan.prompts,
         scan.tool_calls, stored_path(file.path), int(file.parent_session_id is not None),
         file.parent_session_id),
    )
    db.executemany(
        "INSERT INTO note_session VALUES (?,?,?,?,?,?)",
        [(_redacted(note_id), file.session_id, relation.value, span.first_ts, span.last_ts,
          span.count) for (note_id, relation), span in scan.notes.items()],
    )
    db.executemany(
        "INSERT INTO entity_session VALUES (?,?,?,?,?,?,?)",
        [(kind, _redacted(value), file.session_id, source.value, span.first_ts, span.last_ts,
          span.count) for (kind, value, source), span in scan.entities.items()],
    )
    db.execute(
        "INSERT OR REPLACE INTO transcript VALUES (?,?,?,?)",
        (stored_path(file.path), file.size, file.mtime_ns, file.session_id),
    )


def store_recalls(db: sqlite3.Connection, shadow_log: Path) -> int:
    """Replace RECALLED links with the hits in the shadow-mode log. Returns the count."""
    db.execute("DELETE FROM note_session WHERE relation = ?", (Relation.RECALLED.value,))
    spans: dict[tuple[str, str], Span] = {}
    if shadow_log.exists():
        with shadow_log.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                entry = json.loads(line)
                for hit in entry["hits"]:
                    spans.setdefault((hit["note_id"], entry["session_id"]), Span()).see(entry["ts"])
    db.executemany(
        "INSERT INTO note_session VALUES (?,?,?,?,?,?)",
        [(_redacted(note_id), session_id, Relation.RECALLED.value, span.first_ts, span.last_ts,
          span.count) for (note_id, session_id), span in spans.items()],
    )
    return len(spans)


def distinctive_note_entities(notes_index: Path) -> dict[tuple[str, str], list[str]]:
    """Ticket ids and PR refs found in at most DISTINCTIVE_MAX_NOTES notes, with those notes."""
    if not notes_index.is_file():
        return {}
    db = sqlite3.connect(f"file:{notes_index}?mode=ro", uri=True)
    owners: dict[tuple[str, str], list[str]] = {}
    placeholders = ",".join("?" for _ in ENTITY_KINDS)
    for note_id, kind, value in db.execute(
        f"SELECT note_id, kind, value FROM entity WHERE source = 'r1' AND kind IN ({placeholders})",
        [k.value for k in ENTITY_KINDS],
    ):
        owners.setdefault((kind, value), []).append(note_id)
    db.close()
    return {key: notes for key, notes in owners.items() if len(notes) <= DISTINCTIVE_MAX_NOTES}


def store_mentions(db: sqlite3.Connection, notes_index: Path) -> int:
    """Replace MENTIONED links: a session's prompt naming a distinctive note entity."""
    db.execute("DELETE FROM note_session WHERE relation = ?", (Relation.MENTIONED.value,))
    distinctive = distinctive_note_entities(notes_index)
    spans: dict[tuple[str, str], Span] = {}
    for kind, value, session_id, first_ts, last_ts, count in db.execute(
        "SELECT kind, value, session_id, first_ts, last_ts, count FROM entity_session "
        "WHERE source = ?", (EntitySource.PROMPT.value,),
    ):
        for note_id in distinctive.get((kind, value), ()):
            spans.setdefault((note_id, session_id), Span()).merge(first_ts, last_ts, count)
    db.executemany(
        "INSERT INTO note_session VALUES (?,?,?,?,?,?)",
        [(note_id, session_id, Relation.MENTIONED.value, span.first_ts, span.last_ts, span.count)
         for (note_id, session_id), span in spans.items()],
    )
    return len(spans)


def known_note_ids(root: Path) -> frozenset[str]:
    return frozenset(
        note_id_for(f"{p.parent.parent.name}/memory", p.name)
        for p in root.glob("*/memory/*.md") if p.name != MEMORY_INDEX_FILENAME
    )


def _vocabulary_json(notes_index: Path) -> str | None:
    if not notes_index.is_file():
        return None
    db = sqlite3.connect(f"file:{notes_index}?mode=ro", uri=True)
    row = db.execute("SELECT value FROM build_info WHERE key = 'vocabulary'").fetchone()
    db.close()
    return row[0] if row else None


@dataclass
class SessionBuildReport:
    transcripts: int
    scanned: int
    skipped: int
    removed: int
    sessions: int
    links: dict[str, int]
    entity_rows: int
    seconds: float
    scanned_bytes: int
    unreadable: list[str]


def build(projects_root: Path = PROJECTS_ROOT, out_path: Path = SESSIONS_INDEX_PATH,
          shadow_log: Path = SHADOW_LOG, notes_index: Path = SHADOW_INDEX_PATH,
          workers: int = MAX_WORKERS) -> SessionBuildReport:
    """Scan new and changed transcripts, drop sessions whose transcript is gone, then
    recompute the RECALLED and MENTIONED links."""
    started = time.perf_counter()
    db = connect(out_path)
    version = db.execute("SELECT value FROM build_info WHERE key = 'scan_version'").fetchone()
    if version != (SCAN_VERSION,):
        db.execute("DELETE FROM transcript")
    stored = {path: (size, mtime, session_id) for path, size, mtime, session_id
              in db.execute("SELECT path, size, mtime_ns, session_id FROM transcript")}
    readable, unreadable = transcript_files(projects_root)
    files = {stored_path(f.path): f for f in readable}
    removed = 0
    for path, (_, _, session_id) in stored.items():
        if path not in files:
            _delete_session(db, session_id)
            db.execute("DELETE FROM transcript WHERE path = ?", (path,))
            removed += 1
    changed = [f for path, f in files.items()
               if stored.get(path, (None, None))[:2] != (f.size, f.mtime_ns)]
    known_notes = known_note_ids(projects_root)
    vocabulary_json = _vocabulary_json(notes_index)
    changed.sort(key=lambda f: -f.size)
    if workers <= 1 or len(changed) <= 1:
        _init_worker(vocabulary_json, known_notes)
        scans: Iterator[TranscriptScan] = map(_scan_in_worker, changed)
        for scan in scans:
            store_scan(db, scan)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, MAX_WORKERS), initializer=_init_worker,
                                 initargs=(vocabulary_json, known_notes)) as pool:
            for scan in pool.map(_scan_in_worker, changed, chunksize=4):
                store_scan(db, scan)
    store_recalls(db, shadow_log)
    store_mentions(db, notes_index)
    seconds = time.perf_counter() - started
    info = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "build_seconds": f"{seconds:.1f}",
        "scanned": str(len(changed)),
        "transcripts": str(len(files)),
        "scan_version": SCAN_VERSION,
    }
    db.executemany("INSERT OR REPLACE INTO build_info VALUES (?,?)", info.items())
    db.commit()
    links = dict(db.execute("SELECT relation, count(*) FROM note_session GROUP BY relation"))
    (sessions,) = db.execute("SELECT count(*) FROM session").fetchone()
    (entity_rows,) = db.execute("SELECT count(*) FROM entity_session").fetchone()
    db.close()
    return SessionBuildReport(
        transcripts=len(files), scanned=len(changed), skipped=len(files) - len(changed),
        removed=removed, sessions=sessions, links=links, entity_rows=entity_rows,
        seconds=round(seconds, 2), scanned_bytes=sum(f.size for f in changed),
        unreadable=[stored_path(p) for p in unreadable],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS,
                        help=f"worker processes, at most {MAX_WORKERS}")
    args = parser.parse_args(argv)
    report = build(workers=args.workers)
    print(json.dumps(report.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
