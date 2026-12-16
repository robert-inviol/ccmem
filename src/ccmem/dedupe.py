"""The memory check: one note per learned fact.

Sessions save memory notes that say what an existing note already says, so a prompt can
paste several notes with the same content. The check compares notes with their nearest
neighbours and asks Haiku how each close pair relates:

- duplicate (the same fact) or overlap (one adds detail to the other), both notes in the
  same memory folder: the notes are merged into one. The oldest note survives under its own
  file name and name (other places link to it). Haiku writes the merged body from every
  note, keeping each distinct fact and the newer detail. The survivor keeps its
  frontmatter, takes the merged description and lists the absorbed notes under
  `merged_from`. Each absorbed note moves to the archive and its line leaves the folder's
  MEMORY.md. When the description changed, Haiku rewrites the survivor's line's
  hook from its current hook and the absorbed lines' hooks, keeping the current wording.
  Every merge is logged with what undo needs.
- contradiction (they disagree): nothing is merged and no side wins. Both notes get a
  memory-check row in the usefulness record, so every paste of either carries a
  "Disputed: ..." line, and the pair is logged as open until a later check of the changed
  pair finds no disagreement.
- distinct: nothing happens.

Some pairs never merge whatever Haiku says: notes in different memory folders (each
folder's MEMORY.md is what sessions in that project load, and the recall hook does not run
everywhere, so a project keeps its own notes), a project status note with a standing rule
or reference, and notes headed by different tickets. Pairs across folders are still judged,
so a contradiction between projects is marked. Merging pairs join into groups, but a note
joins only when it links to the survivor or to two members, and never when it was judged
distinct from the survivor, so a chain of overlaps cannot pull in an unrelated note.

Closeness is meaning first: the larger of the head and card similarity and the mean-chunk
similarity less a margin, from the meaning vectors store. Keyword overlap (shared content
words) stands in when a note has no vectors yet, and flags a pair on its own when it is
very high. The check compares notes with each other only, never with outside systems.

Two entry points share the same steps:
- check_written: after the background card run, for notes whose text the check has not
  seen (recorded by hash in checked.json). Notes not changed within RECENT_SECONDS are
  recorded without a check; `mem dedupe` covers them.
- plan_backlog and apply_plan: every close pair of every note, grouped transitively.

Loop guard: the check records the hash of every note it writes, so a merged note is never
checked again for its own merge, and merges write files directly, which fires no
Write/Edit hook. One lock (DedupePlaces.lock) keeps two checks from running at once;
rebuilding the index and cards after a merge takes their locks.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from ccmem.local_zone import LOCAL_ZONE

import yaml

from ccmem import llm
from ccmem import usefulness as usefulness_store
from ccmem.activity import Activity, append_jsonl, log_activity, read_jsonl
from ccmem.near_copies import CHUNK_MEAN_MARGIN
from ccmem.notes import Note, load_corpus, memory_folders, parse_note_text
from ccmem.paths import DATA_DIR, MEMORY_INDEX_FILENAME, PROJECTS_ROOT, STATE_DIR, VECTORS_PATH
from ccmem.redact import redact_text
from ccmem.vocabulary import LOCAL

MEANING_BAR = 0.80
"""Closeness at or above which a pair goes to Haiku."""
KEYWORD_BAR = 0.30
"""Keyword overlap that sends a pair to Haiku when either note has no vectors."""
KEYWORD_ALONE_BAR = 0.55
"""Keyword overlap that sends a pair to Haiku whatever its meaning closeness."""
NEIGHBOURS = 5
"""Most neighbours of one written note sent to Haiku."""
RECENT_SECONDS = 24 * 3600
MAX_GROUP = 6
"""Larger groups are reported and left alone: transitive chains that long join notes that
do not all say the same thing."""
MEMORY_INDEX_CAP_BYTES = 24_400
"""Claude Code's size cap for MEMORY.md."""
CHECK_CONCURRENCY = 4
CHECK_SESSION = "memory-check"
DISPUTE_REASON_CHARS = 160
"""Longest reason in the Disputed line a paste carries; the log keeps the whole reason."""
CHECK_PASTE_PREFIX = "check:"

CHECK_PROMPT = (
    "You compare two memory notes that a coding agent keeps. Both are on stdin: note A "
    "(older) and note B (newer). Say how they relate:\n"
    "duplicate: they record the same fact, rule or state, and neither adds anything that "
    "matters.\n"
    "overlap: they are about the same fact, rule or thing, and one adds detail or a newer "
    "state the other lacks; merged they make one note. A newer state of the same work (a PR "
    "that was open is now merged) is overlap.\n"
    "contradiction: they are about the same thing and disagree on a fact, rule, command or "
    "value, so both cannot be right.\n"
    "distinct: they are about different things. Notes about different tickets, PRs, sites, "
    "customers, cameras, repos, hosts, devices, people or projects are distinct even when "
    "they read alike, and so are two different rules on a similar topic. Two status notes "
    "about different tasks within one larger project are distinct. Overlap needs one note "
    "to be a fuller or newer version of the other's subject, so that nothing in either is "
    "about a different subject.\n"
    "Judge only from the two notes, not from outside knowledge.\n"
    "reason: at most 25 words. For a contradiction, state only the disagreement, like: A "
    "says the issuer differs per environment, B says it is the same everywhere."
)
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "relation": {"type": "string",
                     "enum": ["duplicate", "overlap", "contradiction", "distinct"]},
        "reason": {"type": "string"},
    },
    "required": ["relation", "reason"],
    "additionalProperties": False,
}
MERGE_PROMPT = (
    "You merge memory notes that a coding agent keeps about the same thing into one note. "
    "On stdin are the notes, oldest first, each with its date, description and body.\n"
    "description: one line of at most 200 characters saying what the merged note covers, in "
    "the style of the given descriptions.\n"
    "body: the merged markdown body, without frontmatter. Keep every distinct fact, rule, "
    "command, identifier, path, number and name from every note. Where the notes give "
    "different detail about the same thing, keep the newer detail and drop what it "
    "replaces. Say each thing once. Keep the notes' style, including **Why:** and **How to "
    "apply:** lines when they have them. Do not mention merging or the source notes."
)
MERGE_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "body": {"type": "string"},
    },
    "required": ["description", "body"],
    "additionalProperties": False,
}
HOOK_PROMPT = (
    "You update the hook text of one line in a coding agent's memory index: the terse words "
    "after the note's link that say what the note holds. On stdin are the line's current "
    "hook, the hooks of notes just merged into that note, and the merged note's "
    "description. Write the new hook: keep the current hook's wording and every specific in "
    "it (commands, flags, names, numbers) unless the description shows it no longer holds, "
    "and add only what is essential from the merged notes' hooks. At most 150 characters, "
    "terse fragments separated by semicolons, ASCII punctuation only."
)
HOOK_SCHEMA = {
    "type": "object",
    "properties": {"hook": {"type": "string"}},
    "required": ["hook"],
    "additionalProperties": False,
}

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*[A-Za-z0-9]")
_STOPWORDS = frozenset(
    "and are but can does for from has have how into its not our that the their them then "
    "there these this was what when where which who why will with you your use used using "
    "only also any all one two see run when".split())
_INDEX_LINK = re.compile(r"\]\(([^)\s]+)\)")
_TICKET = re.compile(
    r"(?<![A-Za-z0-9])(" + ("|".join(map(re.escape, LOCAL.ticket_prefixes)) or "(?!)")
    + r")-?(\d{2,})(?![0-9])",
    re.IGNORECASE,
)
STATE_KINDS = frozenset({"project"})
STANDING_KINDS = frozenset({"feedback", "reference", "user"})


class Relation(StrEnum):
    DUPLICATE = "duplicate"
    OVERLAP = "overlap"
    CONTRADICTION = "contradiction"
    DISTINCT = "distinct"

    @property
    def merges(self) -> bool:
        return self in (Relation.DUPLICATE, Relation.OVERLAP)


class DedupeError(RuntimeError):
    """A merge or undo that cannot go ahead as asked."""


@dataclass(frozen=True)
class DedupePlaces:
    """Every file the check reads or writes, so tests can point it at a temp directory."""

    projects_root: Path = PROJECTS_ROOT
    dedupe_dir: Path = DATA_DIR / "dedupe"
    vectors: Path = VECTORS_PATH
    cache_dir: Path = DATA_DIR / "cache"
    state_dir: Path = STATE_DIR

    @property
    def archive(self) -> Path:
        return self.dedupe_dir / "archive"

    @property
    def merge_log(self) -> Path:
        return self.dedupe_dir / "merges.jsonl"

    @property
    def contradiction_log(self) -> Path:
        return self.dedupe_dir / "contradictions.jsonl"

    @property
    def checked(self) -> Path:
        return self.dedupe_dir / "checked.json"

    @property
    def check_cache(self) -> Path:
        return self.cache_dir / "dedupe_check"

    @property
    def merge_cache(self) -> Path:
        return self.cache_dir / "dedupe_merge"

    @property
    def hook_cache(self) -> Path:
        return self.cache_dir / "dedupe_hook"

    @property
    def lock(self) -> Path:
        return self.state_dir / "dedupe.lock"

    @property
    def activity_log(self) -> Path:
        return self.state_dir / "activity.jsonl"

    @property
    def usefulness(self) -> Path:
        return usefulness_store.USEFULNESS_PATH


# ----------------------------------------------------------------------------- notes


@dataclass(frozen=True)
class MemoryNote:
    note: Note
    text: str

    @property
    def note_id(self) -> str:
        return self.note.id

    @property
    def path(self) -> Path:
        return self.note.path

    @property
    def folder(self) -> str:
        return self.note.folder

    @property
    def text_hash(self) -> str:
        return text_hash(self.text)

    @property
    def written(self) -> float:
        """When the note was first written, as best known: the earlier of its frontmatter
        `modified` and its file time."""
        mtime = self.path.stat().st_mtime
        try:
            stated = datetime.fromisoformat(self.note.as_of.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return mtime
        return min(stated, mtime)

    def label(self, other_folder: str | None = None) -> str:
        """The file name, with its folder when it differs from other_folder."""
        if other_folder is not None and other_folder == self.folder:
            return self.path.name
        return self.note_id


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_notes(projects_root: Path) -> dict[str, MemoryNote]:
    corpus, _ = load_corpus(root=projects_root, folders=memory_folders(projects_root))
    return {note.id: MemoryNote(note=note, text=note.path.read_text(encoding="utf-8"))
            for note in corpus}


def content_words(text: str) -> frozenset[str]:
    return frozenset(w for w in (m.lower() for m in _WORD.findall(text))
                     if len(w) >= 3 and w not in _STOPWORDS)


def keyword_overlap(a: MemoryNote, b: MemoryNote) -> float:
    """Shared content words over all content words of the two notes' description and body."""
    words_a = content_words(f"{a.note.description}\n{a.note.body}")
    words_b = content_words(f"{b.note.description}\n{b.note.body}")
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


# --------------------------------------------------------------------------- vectors


@dataclass
class NoteVectors:
    """Per memory note: its head vector, its card vector and the mean of its chunk
    vectors, unit length, from the meaning vectors store. Closeness is the same measure as
    ccmem.near_copies, over every note at once with numpy for the all-pairs pass."""

    head: dict[str, Any] = field(default_factory=dict)
    card: dict[str, Any] = field(default_factory=dict)
    chunks: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, store: Path) -> NoteVectors:
        import sqlite3

        import numpy as np

        found = cls()
        if not store.is_file():
            return found
        db = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
        try:
            rows = db.execute("SELECT doc_id, label, vector FROM unit "
                              "WHERE doc_id NOT LIKE 'episodes/%'").fetchall()
        except sqlite3.OperationalError:
            return found
        finally:
            db.close()
        chunk_rows: dict[str, list[Any]] = {}
        for doc_id, label, blob in rows:
            vector = np.frombuffer(blob, dtype=np.float32)
            if label == "head":
                found.head[doc_id] = vector
            elif label == "card":
                found.card[doc_id] = vector
            elif label.startswith("chunk"):
                chunk_rows.setdefault(doc_id, []).append(vector)
        for doc_id, vectors in chunk_rows.items():
            mean = np.mean(vectors, axis=0)
            norm = float(np.linalg.norm(mean))
            if norm:
                found.chunks[doc_id] = mean / norm
        return found

    def closeness(self, a: str, b: str) -> float | None:
        """None when either note has no head vector (not embedded yet)."""
        if a not in self.head or b not in self.head:
            return None
        scores = [float(self.head[a] @ self.head[b])]
        if a in self.card and b in self.card:
            scores.append(float(self.card[a] @ self.card[b]))
        if a in self.chunks and b in self.chunks:
            scores.append(float(self.chunks[a] @ self.chunks[b]) - CHUNK_MEAN_MARGIN)
        return round(max(scores), 4)


# ----------------------------------------------------------------------------- pairs


@dataclass(frozen=True)
class NearPair:
    older: str
    newer: str
    closeness: float | None
    keywords: float

    @property
    def key(self) -> frozenset[str]:
        return frozenset((self.older, self.newer))


def pair_id(a: str, b: str) -> str:
    return hashlib.sha256("\n".join(sorted((a, b))).encode("utf-8")).hexdigest()[:12]


def is_near(closeness: float | None, keywords: float) -> bool:
    if keywords >= KEYWORD_ALONE_BAR:
        return True
    if closeness is None:
        return keywords >= KEYWORD_BAR
    return closeness >= MEANING_BAR


def ordered(a: MemoryNote, b: MemoryNote) -> tuple[MemoryNote, MemoryNote]:
    return (a, b) if (a.written, a.note_id) <= (b.written, b.note_id) else (b, a)


def near_pair(a: MemoryNote, b: MemoryNote, vectors: NoteVectors) -> NearPair:
    older, newer = ordered(a, b)
    return NearPair(older=older.note_id, newer=newer.note_id,
                    closeness=vectors.closeness(older.note_id, newer.note_id),
                    keywords=round(keyword_overlap(older, newer), 4))


def near_pairs(notes: dict[str, MemoryNote], vectors: NoteVectors,
               focus: Iterable[str] | None = None,
               kept_apart: frozenset[frozenset[str]] = frozenset()) -> list[NearPair]:
    """Close pairs among the notes, best first. With focus, only pairs touching a focus
    note, at most NEIGHBOURS per focus note. Pairs kept apart by an undo are left out."""
    ids = sorted(notes)
    found: dict[frozenset[str], NearPair] = {}
    if focus is None:
        for position, a in enumerate(ids):
            for b in ids[position + 1:]:
                pair = near_pair(notes[a], notes[b], vectors)
                if is_near(pair.closeness, pair.keywords) and pair.key not in kept_apart:
                    found[pair.key] = pair
    else:
        for a in sorted(set(focus) & set(notes)):
            pairs = [near_pair(notes[a], notes[b], vectors) for b in ids if b != a]
            pairs = [p for p in pairs if is_near(p.closeness, p.keywords)
                     and p.key not in kept_apart]
            pairs.sort(key=lambda p: (-(p.closeness or 0.0), -p.keywords))
            for pair in pairs[:NEIGHBOURS]:
                found.setdefault(pair.key, pair)
    return sorted(found.values(), key=lambda p: (-(p.closeness or 0.0), -p.keywords,
                                                 p.older, p.newer))


# ------------------------------------------------------------------------ classifier


@dataclass(frozen=True)
class Verdict:
    pair: NearPair
    relation: Relation
    reason: str


def note_for_model(label: str, note: MemoryNote) -> str:
    day = datetime.fromtimestamp(note.path.stat().st_mtime, LOCAL_ZONE).date().isoformat()
    return (f"{label}: {note.path.name} (written {day})\n"
            f"Description: {redact_text(note.note.description).text}\n\n"
            f"{redact_text(note.note.body).text}")


def classify(pairs: Sequence[NearPair], notes: dict[str, MemoryNote], places: DedupePlaces,
             usage: llm.Usage) -> tuple[list[Verdict], dict[str, str]]:
    """Haiku's verdict on each pair (cached by both notes' text), and "older ~ newer" to
    error for pairs it could not judge."""
    lock = threading.Lock()
    verdicts: list[Verdict] = []
    failures: dict[str, str] = {}

    def work(pair: NearPair) -> None:
        stdin_text = (note_for_model("Note A", notes[pair.older]) + "\n\n---\n\n"
                      + note_for_model("Note B", notes[pair.newer]))
        try:
            out = llm._cached_call(places.check_cache, stdin_text, CHECK_PROMPT, stdin_text,
                                   CHECK_SCHEMA, usage, lock)
        except llm.LlmCallError as error:
            with lock:
                failures[f"{pair.older} ~ {pair.newer}"] = str(error)[:300]
            return
        with lock:
            verdicts.append(Verdict(pair=pair, relation=Relation(out["relation"]),
                                    reason=str(out["reason"]).strip()))

    with ThreadPoolExecutor(max_workers=CHECK_CONCURRENCY) as pool:
        list(pool.map(work, pairs))
    order = {p.key: n for n, p in enumerate(pairs)}
    verdicts.sort(key=lambda v: order[v.pair.key])
    return verdicts, failures


# ---------------------------------------------------------------------------- groups


@dataclass
class MergeGroup:
    survivor: str
    absorbed: list[str]
    verdicts: list[Verdict]
    skipped: str | None = None
    """Why the group is left alone, or None when it merges."""

    @property
    def members(self) -> list[str]:
        return [self.survivor, *self.absorbed]

    @property
    def relation(self) -> Relation:
        relations = {v.relation for v in self.verdicts}
        return Relation.OVERLAP if Relation.OVERLAP in relations else Relation.DUPLICATE


def survivor_of(members: Iterable[MemoryNote]) -> MemoryNote:
    """The oldest note."""
    return min(members, key=lambda n: (n.written, n.note_id))


def tickets_of(note: MemoryNote) -> frozenset[str]:
    """Ticket ids in the note's file name, name and description, like ABC-2928."""
    text = f"{note.path.stem} {note.note.name} {note.note.description}"
    return frozenset(f"{kind.upper()}-{number}" for kind, number in _TICKET.findall(text))


def ruled_apart(a: MemoryNote, b: MemoryNote) -> str | None:
    """Why two notes never merge whatever Haiku says, or None: notes in different memory
    folders, a project status note and a standing rule or reference, or notes headed by
    different tickets."""
    if a.folder != b.folder:
        return "different memory folders"
    kinds = {a.note.kind, b.note.kind}
    if kinds & STATE_KINDS and kinds & STANDING_KINDS:
        return "a project status note and a standing rule or reference"
    tickets_a, tickets_b = tickets_of(a), tickets_of(b)
    if tickets_a and tickets_b and not tickets_a & tickets_b:
        return f"different tickets ({', '.join(sorted(tickets_a | tickets_b))})"
    return None


def components(ids: Iterable[str], edges: set[frozenset[str]]) -> list[set[str]]:
    """Connected components of the given notes over the edges among them."""
    remaining = set(ids)
    found = []
    while remaining:
        start = min(remaining)
        component, frontier = {start}, [start]
        while frontier:
            current = frontier.pop()
            for other in list(remaining - component):
                if frozenset((current, other)) in edges:
                    component.add(other)
                    frontier.append(other)
        remaining -= component
        found.append(component)
    return found


def pruned(component: set[str], survivor: str, edges: set[frozenset[str]],
           blocking: set[frozenset[str]]) -> set[str]:
    """The component without notes judged distinct from the survivor and without notes
    joined only through a chain: each absorbed note links to the survivor or to two
    other members."""
    group = set(component)
    while True:
        drop = None
        for note_id in sorted(group - {survivor}):
            with_survivor = frozenset((note_id, survivor))
            links = sum(1 for other in group
                        if other != note_id and frozenset((note_id, other)) in edges)
            if with_survivor in blocking or (with_survivor not in edges and links < 2):
                drop = note_id
                break
        if drop is None:
            return group
        group.discard(drop)


def merge_groups(verdicts: Sequence[Verdict], notes: dict[str, MemoryNote]) -> list[MergeGroup]:
    """Group notes linked by duplicate or overlap verdicts. Pairs ruled apart do not link.
    Each connected group keeps its survivor and the notes that link to it directly or to
    two members; the rest are grouped again among themselves. A group holding a
    contradicting pair, a note the redactor would change, or more than MAX_GROUP notes is
    marked skipped."""
    edges = {v.pair.key for v in verdicts if v.relation.merges
             and ruled_apart(notes[v.pair.older], notes[v.pair.newer]) is None}
    blocking = {v.pair.key for v in verdicts if not v.relation.merges}
    pending = [c for c in components({n for e in edges for n in e}, edges) if len(c) > 1]
    groups = []
    while pending:
        component = pending.pop()
        survivor = survivor_of(notes[i] for i in component).note_id
        kept = pruned(component, survivor, edges, blocking)
        pending += [c for c in components(component - kept, edges) if len(c) > 1]
        if len(kept) < 2:
            continue
        own = [v for v in verdicts if v.pair.key <= kept]
        group = MergeGroup(survivor=survivor,
                           absorbed=sorted(kept - {survivor}, key=lambda i: (notes[i].written, i)),
                           verdicts=[v for v in own if v.pair.key in edges])
        if any(v.relation is Relation.CONTRADICTION for v in own):
            group.skipped = "two of its notes contradict each other"
        elif len(kept) > MAX_GROUP:
            group.skipped = f"{len(kept)} notes, more than {MAX_GROUP}; merge by hand"
        elif any(redact_text(notes[i].text).text != notes[i].text for i in kept):
            group.skipped = "a note holds text the redactor replaces; merge by hand"
        groups.append(group)
    groups.sort(key=lambda g: (g.skipped is not None, g.survivor))
    return groups


# ----------------------------------------------------------------------- frontmatter


def frontmatter_of(text: str) -> tuple[dict[str, Any], list[str], str]:
    """Parsed frontmatter, its raw lines and the body after it."""
    match = _FRONTMATTER.match(text)
    if not match:
        return {}, [], text
    try:
        loaded = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        loaded = None
    return (loaded if isinstance(loaded, dict) else {}), match.group(1).splitlines(), \
        text[match.end():]


def _without_key(lines: list[str], key: str) -> tuple[list[str], int | None]:
    """The lines without a top-level key and its indented continuation lines, and where the
    key was."""
    out: list[str] = []
    position: int | None = None
    skipping = False
    for line in lines:
        if skipping and (line.startswith((" ", "\t", "-")) or not line.strip()):
            continue
        skipping = False
        if re.match(rf"^{re.escape(key)}\s*:", line):
            position = len(out)
            skipping = True
            continue
        out.append(line)
    return out, position


def merged_note_text(original: str, description: str, merged_from: Sequence[str],
                     body: str) -> str:
    """The survivor's new text: its own frontmatter with the merged description and the
    merged_from list, then the merged body."""
    _, lines, _ = frontmatter_of(original)
    lines, at = _without_key(lines, "description")
    described = f"description: {json.dumps(description, ensure_ascii=False)}"
    if at is None:
        name_at = next((n for n, line in enumerate(lines) if line.startswith("name:")), -1)
        at = name_at + 1
    lines.insert(at, described)
    lines, _ = _without_key(lines, "merged_from")
    metadata_at = next((n for n, line in enumerate(lines) if line.startswith("metadata:")),
                       len(lines))
    lines.insert(metadata_at, f"merged_from: {json.dumps(list(merged_from))}")
    return "---\n" + "\n".join(lines) + "\n---\n\n" + body.strip() + "\n"


# ------------------------------------------------------------------------ MEMORY.md


@dataclass(frozen=True)
class IndexEdit:
    """One change to a MEMORY.md: a removed line (old set, new None) or a replaced one."""

    index: str
    """Path of the MEMORY.md."""
    old: str | None
    new: str | None
    after: str | None
    """The line before the removed one, to put it back in place."""
    line_number: int


def index_line_numbers(lines: Sequence[str], filename: str) -> list[int]:
    """Lines of a MEMORY.md that link to filename."""
    return [n for n, line in enumerate(lines)
            if any(Path(target).name == filename and "/" not in target.removeprefix("./")
                   for target in _INDEX_LINK.findall(line))]


_HOOKED_LINE = re.compile(r"^(.*?\]\([^)]*\)\s+[-\u2014]\s+)(.*)$")

HookWriter = Callable[[str, list[str]], str]
"""The new hook for the survivor's line, from its current hook and the absorbed notes'."""


def hook_of(line: str) -> str | None:
    """The text after an index line's link and " - ", None when it has none."""
    match = _HOOKED_LINE.match(line)
    return match.group(2) if match else None


def with_hook(line: str, hook: str) -> str:
    """The index line with the text after its link's " - " replaced by hook."""
    match = _HOOKED_LINE.match(line)
    return f"{match.group(1)}{hook}" if match else line


def edit_indexes(projects_root: Path, survivor: MemoryNote, absorbed: Sequence[MemoryNote],
                 hook_writer: HookWriter | None) -> list[IndexEdit]:
    """Remove the absorbed notes' lines from their folders' MEMORY.md and, when hook_writer
    is given, give the survivor's line the hook it writes from the line's current hook and
    the absorbed lines' hooks, unless that would take the file over the cap. Every other
    line stays."""
    edits: list[IndexEdit] = []
    by_index: dict[Path, list[MemoryNote]] = {}
    for note in absorbed:
        by_index.setdefault(projects_root / note.folder / MEMORY_INDEX_FILENAME, []).append(note)
    survivor_index = projects_root / survivor.folder / MEMORY_INDEX_FILENAME
    absorbed_hooks: list[str] = []
    for index, notes_here in by_index.items():
        if index.is_file():
            lines = index.read_text(encoding="utf-8").split("\n")
            for note in notes_here:
                absorbed_hooks += [h for n in index_line_numbers(lines, note.path.name)
                                   if (h := hook_of(lines[n]))]
    for index in sorted(set(by_index) | {survivor_index}):
        if not index.is_file():
            continue
        text = index.read_text(encoding="utf-8")
        lines = text.split("\n")
        changed: list[IndexEdit] = []
        doomed: set[int] = set()
        for note in by_index.get(index, []):
            for number in index_line_numbers(lines, note.path.name):
                if number not in doomed:
                    doomed.add(number)
                    changed.append(IndexEdit(index=str(index), old=lines[number], new=None,
                                             after=lines[number - 1] if number else None,
                                             line_number=number))
        replaced: dict[int, str] = {}
        if index == survivor_index and hook_writer is not None:
            for number in index_line_numbers(lines, survivor.path.name):
                current = hook_of(lines[number])
                if current is None:
                    continue
                updated = with_hook(lines[number], hook_writer(current, absorbed_hooks))
                if updated != lines[number]:
                    replaced[number] = updated
        trial = [replaced.get(n, line) for n, line in enumerate(lines) if n not in doomed]
        if replaced and len("\n".join(trial).encode("utf-8")) > MEMORY_INDEX_CAP_BYTES:
            replaced = {}
            trial = [line for n, line in enumerate(lines) if n not in doomed]
        changed += [IndexEdit(index=str(index), old=lines[n], new=new, after=None,
                              line_number=n) for n, new in replaced.items()]
        if changed:
            write_atomic(index, "\n".join(trial))
            edits += changed
    return edits


def undo_index_edits(edits: Sequence[IndexEdit]) -> None:
    """Put removed lines back after the line they followed (or at their old position) and
    turn replaced lines back, leaving every other line as it is now."""
    for index_path in sorted({e.index for e in edits}):
        index = Path(index_path)
        lines = index.read_text(encoding="utf-8").split("\n") if index.is_file() else []
        mine = [e for e in edits if e.index == index_path]
        for edit in mine:
            if edit.new is not None and edit.new in lines:
                lines[lines.index(edit.new)] = edit.old or ""
        for edit in sorted((e for e in mine if e.new is None), key=lambda e: e.line_number):
            if edit.old is None or edit.old in lines:
                continue
            if edit.after is not None and edit.after in lines:
                lines.insert(lines.index(edit.after) + 1, edit.old)
            else:
                lines.insert(min(edit.line_number, len(lines)), edit.old)
        write_atomic(index, "\n".join(lines))


# ------------------------------------------------------------------------------ files


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def archived_name(note_id: str) -> str:
    return note_id.replace("/", "__")


@contextmanager
def held(lock_path: Path) -> Iterator[None]:
    """Hold an exclusive flock on lock_path, waiting for it."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def read_checked(places: DedupePlaces) -> dict[str, str]:
    if not places.checked.is_file():
        return {}
    return dict(json.loads(places.checked.read_text(encoding="utf-8")))


def write_checked(places: DedupePlaces, checked: dict[str, str]) -> None:
    places.dedupe_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(places.checked, json.dumps(checked, indent=0, sort_keys=True))


def now_iso() -> str:
    return datetime.now(LOCAL_ZONE).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- merge


@dataclass
class MergeRecord:
    merge_id: str
    ts: str
    trigger: str
    relation: str
    survivor: str
    survivor_path: str
    absorbed: list[dict[str, Any]]
    """Each absorbed note: note_id, path, archived (file in the archive), mtime_ns, hash."""
    survivor_before: str
    """The survivor's pre-merge text in the archive."""
    survivor_before_hash: str
    survivor_before_mtime_ns: int
    survivor_after_hash: str
    description_changed: bool
    reasons: list[str]
    index_edits: list[dict[str, Any]]


def merge_input(members: Sequence[MemoryNote]) -> str:
    return "\n\n---\n\n".join(
        note_for_model(f"Note {n + 1}", note)
        for n, note in enumerate(sorted(members, key=lambda m: (m.written, m.note_id))))


def merged_hook(current: str, absorbed_hooks: Sequence[str], description: str,
                places: DedupePlaces, usage: llm.Usage) -> str:
    """Haiku's hook for a survivor's index line; the current hook when the answer is empty."""
    listed = "\n".join(f"- {redact_text(h).text}" for h in absorbed_hooks) or "- (none)"
    stdin_text = (f"Current hook: {redact_text(current).text}\n"
                  f"Hooks of the notes merged into it:\n{listed}\n"
                  f"Merged note's description: {redact_text(description).text}")
    out = llm._cached_call(places.hook_cache, stdin_text, HOOK_PROMPT, stdin_text, HOOK_SCHEMA,
                           usage, threading.Lock())
    return str(out["hook"]).strip() or current


def merge(group: MergeGroup, notes: dict[str, MemoryNote], places: DedupePlaces,
          usage: llm.Usage, trigger: str) -> MergeRecord:
    """Merge one group: Haiku writes the merged note, the survivor takes it, the absorbed
    notes move to the archive and leave their MEMORY.md, and the merge is logged."""
    survivor = notes[group.survivor]
    absorbed = [notes[i] for i in group.absorbed]
    for note in (survivor, *absorbed):
        if note.path.read_text(encoding="utf-8") != note.text:
            raise DedupeError(f"{note.note_id} changed while being checked")
    stdin_text = merge_input([survivor, *absorbed])
    out = llm._cached_call(places.merge_cache, stdin_text, MERGE_PROMPT, stdin_text,
                           MERGE_SCHEMA, usage, threading.Lock())
    body, description = str(out["body"]).strip(), str(out["description"]).strip()
    if not body or not description:
        raise DedupeError(f"the merged note for {survivor.note_id} came back empty")
    front, _, _ = frontmatter_of(survivor.text)
    earlier = front.get("merged_from") or []
    merged_from = [*([str(x) for x in earlier] if isinstance(earlier, list) else [str(earlier)]),
                   *(note.label(survivor.folder) for note in absorbed)]
    new_text = merged_note_text(survivor.text, description, merged_from, body)

    stamp = datetime.now(LOCAL_ZONE).strftime("%Y%m%dT%H%M%S")
    merge_id = f"{stamp}-{pair_id(survivor.note_id, ','.join(group.absorbed))[:6]}"
    folder = places.archive / merge_id
    folder.mkdir(parents=True, exist_ok=False)
    before = folder / f"survivor-before__{archived_name(survivor.note_id)}"
    before.write_text(survivor.text, encoding="utf-8")
    before_mtime = survivor.path.stat().st_mtime_ns
    absorbed_records = []
    for note in absorbed:
        target = folder / archived_name(note.note_id)
        shutil.copy2(note.path, target)
        absorbed_records.append({"note_id": note.note_id, "path": str(note.path),
                                 "archived": target.name,
                                 "mtime_ns": note.path.stat().st_mtime_ns,
                                 "hash": note.text_hash})
    write_atomic(survivor.path, new_text)
    for note in absorbed:
        note.path.unlink()
    description_changed = description != survivor.note.description

    def write_hook(current: str, absorbed_hooks: list[str]) -> str:
        return merged_hook(current, absorbed_hooks, description, places, usage)

    edits = edit_indexes(places.projects_root, survivor, absorbed,
                         write_hook if description_changed else None)
    record = MergeRecord(
        merge_id=merge_id, ts=now_iso(), trigger=trigger, relation=group.relation.value,
        survivor=survivor.note_id, survivor_path=str(survivor.path),
        absorbed=absorbed_records, survivor_before=before.name,
        survivor_before_hash=survivor.text_hash, survivor_before_mtime_ns=before_mtime,
        survivor_after_hash=text_hash(new_text), description_changed=description_changed,
        reasons=[f"{Path(v.pair.older).name} ~ {Path(v.pair.newer).name}: {v.relation.value}, "
                 f"{v.reason}" for v in group.verdicts],
        index_edits=[asdict(e) for e in edits])
    append_jsonl(places.merge_log, {"kind": "merge", **asdict(record)})
    return record


# ------------------------------------------------------------------- contradictions


@dataclass(frozen=True)
class Contradiction:
    pair_id: str
    notes: tuple[str, str]
    reason: str
    ts: str


def mark_contradiction(verdict: Verdict, places: DedupePlaces) -> Contradiction:
    """Mark both notes disputed in the usefulness record and log the pair as open."""
    a, b = verdict.pair.older, verdict.pair.newer
    found = Contradiction(pair_id=pair_id(a, b), notes=(a, b), reason=verdict.reason,
                          ts=now_iso())
    paste_id = CHECK_PASTE_PREFIX + found.pair_id
    usefulness_store.remove_judgements(places.usefulness, paste_id)
    reason = shortened(verdict.reason.strip().rstrip("."), DISPUTE_REASON_CHARS)
    usefulness_store.record_judgements(places.usefulness, [
        usefulness_store.Judgement(
            paste_id=paste_id, unit_id=unit, session_id=CHECK_SESSION, paste_ts=found.ts,
            outcome=usefulness_store.Outcome.CONTRADICTED,
            reason=f"it disagrees with {Path(other).name}: {reason}", evidence_uuid="",
            judged_by=usefulness_store.JudgedBy.CHECK, judged_at=found.ts)
        for unit, other in ((a, b), (b, a))])
    append_jsonl(places.contradiction_log, {"kind": "open", **asdict(found)})
    return found


def shortened(text: str, chars: int) -> str:
    """text cut at a word boundary to at most chars characters, ending " [...]" when cut."""
    if len(text) <= chars:
        return text
    return text[:chars].rsplit(" ", 1)[0].rstrip(" ,;:.") + " [...]"


def resolve_contradiction(found: Contradiction, places: DedupePlaces, why: str) -> None:
    usefulness_store.remove_judgements(places.usefulness, CHECK_PASTE_PREFIX + found.pair_id)
    append_jsonl(places.contradiction_log, {"kind": "resolved", "pair_id": found.pair_id,
                                            "notes": list(found.notes), "why": why,
                                            "ts": now_iso()})


def open_contradictions(places: DedupePlaces) -> list[Contradiction]:
    """Pairs flagged and not resolved since, newest first."""
    latest: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(places.contradiction_log):
        latest[record["pair_id"]] = record
    found = [Contradiction(pair_id=r["pair_id"], notes=tuple(r["notes"]), reason=r["reason"],
                           ts=r["ts"]) for r in latest.values() if r["kind"] == "open"]
    return sorted(found, key=lambda c: c.ts, reverse=True)


# ------------------------------------------------------------------------- the check


@dataclass
class CheckRun:
    """What one check or backlog run found and did."""

    trigger: str
    notes: int = 0
    checked: list[str] = field(default_factory=list)
    pairs: int = 0
    verdicts: list[Verdict] = field(default_factory=list)
    groups: list[MergeGroup] = field(default_factory=list)
    merges: list[MergeRecord] = field(default_factory=list)
    contradictions: list[Contradiction] = field(default_factory=list)
    resolved: list[str] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    usage: llm.Usage = field(default_factory=llm.Usage)
    seconds: float = 0.0

    def log(self, places: DedupePlaces) -> None:
        log_activity(
            Activity.MEMORY_CHECKED, log=places.activity_log, trigger=self.trigger,
            status="failed" if self.failures else "done", notes=self.notes,
            checked=len(self.checked), pairs=self.pairs,
            merged=sum(len(m.absorbed) for m in self.merges), merges=len(self.merges),
            contradictions=len(self.contradictions), resolved=len(self.resolved),
            model_calls=self.usage.calls, cached=self.usage.cached,
            cost_usd=round(self.usage.cost_usd, 4), seconds=self.seconds,
            failures=[f"{key}: {error}" for key, error in self.failures.items()])


def kept_apart(places: DedupePlaces) -> frozenset[frozenset[str]]:
    """Pairs of notes an undo split: never merged again by the check."""
    pairs: set[frozenset[str]] = set()
    for record in read_jsonl(places.merge_log):
        if record.get("kind") == "undo":
            pairs |= {frozenset(p) for p in record.get("pairs", [])}
    return frozenset(pairs)


def plan(notes: dict[str, MemoryNote], places: DedupePlaces, focus: Iterable[str] | None,
         trigger: str, every_pair: bool = False) -> CheckRun:
    """Find close pairs (touching focus, or all), have Haiku judge them and group the
    merging ones. Open contradictions touching a focus note are judged again. With
    every_pair, every pair of the notes is judged however close it is."""
    started = time.perf_counter()
    run = CheckRun(trigger=trigger, notes=len(notes))
    focus_set = set(focus) if focus is not None else None
    run.checked = sorted(focus_set) if focus_set is not None else sorted(notes)
    vectors = NoteVectors.load(places.vectors)
    if every_pair:
        ids = sorted(notes)
        pairs = [near_pair(notes[a], notes[b], vectors)
                 for n, a in enumerate(ids) for b in ids[n + 1:]]
    else:
        pairs = near_pairs(notes, vectors, focus_set, kept_apart(places))
    if focus_set is not None:
        listed = {p.key for p in pairs}
        for found in open_contradictions(places):
            a, b = found.notes
            if (a in focus_set or b in focus_set) and a in notes and b in notes \
                    and frozenset(found.notes) not in listed:
                pairs.append(near_pair(notes[a], notes[b], vectors))
    run.pairs = len(pairs)
    run.verdicts, run.failures = classify(pairs, notes, places, run.usage)
    run.groups = merge_groups(run.verdicts, notes)
    run.seconds = round(time.perf_counter() - started, 2)
    return run


def apply_plan(run: CheckRun, notes: dict[str, MemoryNote], places: DedupePlaces) -> bool:
    """Merge every group not skipped, mark contradictions (a contradiction of an absorbed
    note passes to its survivor, whose merged text holds the same claim), resolve open pairs
    that no longer disagree, and record the hash of every note checked or written (not of
    notes in a pair Haiku could not judge, so the next check tries again). True when a note
    file changed."""
    started = time.perf_counter()
    checked = read_checked(places)
    gone: set[str] = set()
    for group in run.groups:
        if group.skipped:
            continue
        try:
            record = merge(group, notes, places, run.usage, run.trigger)
        except (DedupeError, llm.LlmCallError, OSError) as error:
            group.skipped = f"merge failed: {error}"[:300]
            run.failures[group.survivor] = group.skipped
            continue
        run.merges.append(record)
        checked[record.survivor] = record.survivor_after_hash
        for note_id in group.absorbed:
            checked.pop(note_id, None)
            gone.add(note_id)
    verdict_of = {v.pair.key: v for v in run.verdicts}
    open_now = {c.pair_id: c for c in open_contradictions(places)}
    moved = {a["note_id"]: m.survivor for m in run.merges for a in m.absorbed}
    marked: set[frozenset[str]] = set()

    def mark(a: str, b: str, reason: str) -> None:
        a, b = moved.get(a, a), moved.get(b, b)
        if a == b or frozenset((a, b)) in marked or a not in notes or b not in notes:
            return
        marked.add(frozenset((a, b)))
        older, newer = ordered(notes[a], notes[b])
        pair = NearPair(older=older.note_id, newer=newer.note_id, closeness=None, keywords=0.0)
        run.contradictions.append(mark_contradiction(
            Verdict(pair=pair, relation=Relation.CONTRADICTION, reason=reason), places))

    for verdict in run.verdicts:
        if verdict.relation is Relation.CONTRADICTION:
            mark(verdict.pair.older, verdict.pair.newer, verdict.reason)
    for found in open_now.values():
        verdict = verdict_of.get(frozenset(found.notes))
        if set(found.notes) & gone:
            resolve_contradiction(found, places, "a note was merged into another")
            run.resolved.append(found.pair_id)
            mark(*found.notes, found.reason)
        elif verdict is not None and verdict.relation is not Relation.CONTRADICTION:
            resolve_contradiction(found, places, f"checked again: {verdict.relation.value}")
            run.resolved.append(found.pair_id)
    unjudged = {part for key in run.failures for part in key.split(" ~ ")}
    merged = {m.survivor for m in run.merges}
    for note_id in run.checked:
        if note_id in notes and not {note_id} & (gone | merged | unjudged):
            checked[note_id] = notes[note_id].text_hash
    write_checked(places, checked)
    run.seconds = round(run.seconds + time.perf_counter() - started, 2)
    return bool(run.merges)


Rebuild = Callable[[str, bool], None]
"""Rebuild the notes index, cards and vectors after a change: (reason, cards lock held)."""


def rebuild_after_change(reason: str, holding_cards_lock: bool,
                         locations: Any = None) -> None:
    """Rebuild the notes index under its lock (which refreshes the vectors), then write
    cards for the changed notes under the cards lock unless the caller holds it."""
    from ccmem import cli, jobs

    locations = locations or cli.Locations()
    with held(locations.state_dir / jobs.INDEX_LOCK.name):
        cli.run_index(locations, notes=True, sessions=False, reason=reason)
    if holding_cards_lock:
        cli.run_cards(locations, reason)
    else:
        with held(locations.state_dir / jobs.CARDS_LOCK.name):
            cli.run_cards(locations, reason)


def check_written(places: DedupePlaces = DedupePlaces(), holding_cards_lock: bool = False,
                  rebuild: Rebuild | None = None, now: float | None = None) -> CheckRun:
    """Check the notes whose text the check has not seen and that changed within
    RECENT_SECONDS against their neighbours, merge or mark what it finds, and rebuild when
    a note changed. Older unseen notes are recorded without a check."""
    rebuild = rebuild or rebuild_after_change
    with held(places.lock):
        notes = load_notes(places.projects_root)
        checked = read_checked(places)
        moment = time.time() if now is None else now
        unseen = [n for n in notes.values() if checked.get(n.note_id) != n.text_hash]
        recent = [n.note_id for n in unseen
                  if moment - n.path.stat().st_mtime <= RECENT_SECONDS]
        if len(recent) != len(unseen):
            for note in unseen:
                if note.note_id not in recent:
                    checked[note.note_id] = note.text_hash
            write_checked(places, checked)
        run = CheckRun(trigger="note written", notes=len(notes))
        if recent:
            run = plan(notes, places, recent, "note written")
            changed = apply_plan(run, notes, places)
            run.log(places)
            if changed:
                rebuild("notes merged by the memory check", holding_cards_lock)
    return run


def plan_backlog(places: DedupePlaces = DedupePlaces()) -> tuple[CheckRun, dict[str, MemoryNote]]:
    """Every close pair of every note judged and grouped; nothing written."""
    with held(places.lock):
        notes = load_notes(places.projects_root)
        return plan(notes, places, None, "backlog"), notes


def apply_backlog(places: DedupePlaces = DedupePlaces(), rebuild: Rebuild | None = None
                  ) -> CheckRun:
    """Judge every close pair (from cache where judged before), merge the groups, mark the
    contradictions and rebuild."""
    rebuild = rebuild or rebuild_after_change
    with held(places.lock):
        notes = load_notes(places.projects_root)
        run = plan(notes, places, None, "backlog")
        changed = apply_plan(run, notes, places)
        run.log(places)
    if changed:
        rebuild("notes merged by mem dedupe", False)
    return run


# ------------------------------------------------------------------------------ undo


def merge_records(places: DedupePlaces) -> tuple[list[dict[str, Any]], set[str]]:
    """Every merge record, oldest first, and the ids of the merges undone."""
    merges, undone = [], set()
    for record in read_jsonl(places.merge_log):
        if record.get("kind") == "merge":
            merges.append(record)
        elif record.get("kind") == "undo":
            undone.add(record["merge_id"])
    return merges, undone


def undo(merge_id: str, places: DedupePlaces = DedupePlaces(), force: bool = False,
         rebuild: Rebuild | None = None, rebuild_after: bool = True,
         keep_apart: bool = True) -> dict[str, Any]:
    """Put a merge back: the absorbed notes return from the archive with their file times,
    the survivor gets its pre-merge text and time, and the MEMORY.md lines come back. With
    keep_apart the notes are then kept apart from each other. Refuses when the survivor changed since the
    merge (unless force) or an absorbed file's place is taken."""
    rebuild = rebuild or rebuild_after_change
    with held(places.lock):
        merges, undone = merge_records(places)
        record = next((m for m in merges if m["merge_id"] == merge_id), None)
        if record is None:
            raise DedupeError(f"no merge {merge_id}")
        if merge_id in undone:
            raise DedupeError(f"merge {merge_id} is already undone")
        survivor = Path(record["survivor_path"])
        folder = places.archive / merge_id
        current = survivor.read_text(encoding="utf-8") if survivor.is_file() else None
        if current is not None and text_hash(current) != record["survivor_after_hash"] \
                and not force:
            raise DedupeError(f"{record['survivor']} changed since merge {merge_id}; "
                              "--force restores its pre-merge text anyway")
        for absorbed in record["absorbed"]:
            if Path(absorbed["path"]).exists():
                raise DedupeError(f"{absorbed['path']} exists again; move it away first")
        if current is not None and text_hash(current) != record["survivor_after_hash"]:
            (folder / f"survivor-at-undo__{archived_name(record['survivor'])}").write_text(
                current, encoding="utf-8")
        before = (folder / record["survivor_before"]).read_text(encoding="utf-8")
        write_atomic(survivor, before)
        os.utime(survivor, ns=(record["survivor_before_mtime_ns"],
                               record["survivor_before_mtime_ns"]))
        for absorbed in record["absorbed"]:
            target = Path(absorbed["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(folder / absorbed["archived"], target)
            os.utime(target, ns=(absorbed["mtime_ns"], absorbed["mtime_ns"]))
        undo_index_edits([IndexEdit(**e) for e in record["index_edits"]])
        members = [record["survivor"], *(a["note_id"] for a in record["absorbed"])]
        pairs = ([[a, b] for n, a in enumerate(members) for b in members[n + 1:]]
                 if keep_apart else [])
        checked = read_checked(places)
        checked[record["survivor"]] = record["survivor_before_hash"]
        for absorbed in record["absorbed"]:
            checked[absorbed["note_id"]] = absorbed["hash"]
        write_checked(places, checked)
        undo_record = {"kind": "undo", "merge_id": merge_id, "ts": now_iso(),
                       "pairs": pairs, "forced": force}
        append_jsonl(places.merge_log, undo_record)
        log_activity(Activity.MERGE_UNDONE, log=places.activity_log, merge_id=merge_id,
                     survivor=record["survivor"], restored=len(record["absorbed"]))
    if rebuild_after:
        rebuild(f"merge {merge_id} undone", False)
    return undo_record


def undo_all(places: DedupePlaces = DedupePlaces(), force: bool = False,
             rebuild: Rebuild | None = None) -> list[str]:
    """Undo every merge not undone yet, newest first; returns their ids."""
    merges, undone = merge_records(places)
    ids = [m["merge_id"] for m in reversed(merges) if m["merge_id"] not in undone]
    for merge_id in ids:
        undo(merge_id, places, force, rebuild, rebuild_after=False)
    if ids:
        (rebuild or rebuild_after_change)("every merge undone", False)
    return ids


def crosses_folders(record: dict[str, Any]) -> bool:
    """Whether a logged merge absorbed a note from another memory folder than its
    survivor's."""
    return any(note_folder(a["note_id"]) != note_folder(record["survivor"])
               for a in record["absorbed"])


def note_folder(note_id: str) -> str:
    return note_id.rsplit("/", 1)[0]


@dataclass
class FolderSplit:
    """What undo_cross_folder did: the merges undone and the same-folder merges made
    again from their members."""

    undone: list[str] = field(default_factory=list)
    remerged: list[MergeRecord] = field(default_factory=list)
    runs: list[CheckRun] = field(default_factory=list)


def undo_cross_folder(places: DedupePlaces = DedupePlaces(), force: bool = False,
                      rebuild: Rebuild | None = None) -> FolderSplit:
    """Undo every standing merge that absorbed a note from another memory folder, newest
    first, then judge and merge again the members that share a folder, so the part of a
    merge within one folder stands. Members of an undone merge are not kept apart: notes in
    different folders never merge anyway."""
    merges, undone = merge_records(places)
    targets = [m for m in reversed(merges) if m["merge_id"] not in undone and crosses_folders(m)]
    split = FolderSplit()
    for record in targets:
        undo(record["merge_id"], places, force, rebuild, rebuild_after=False, keep_apart=False)
        split.undone.append(record["merge_id"])
    merge_same_folder_parts(targets, places, split)
    if split.undone:
        (rebuild or rebuild_after_change)("merges across memory folders undone", False)
    return split


def merge_same_folder_parts(records: Sequence[dict[str, Any]], places: DedupePlaces,
                            split: FolderSplit) -> None:
    """For each logged merge, judge every pair of its members that share a folder (they
    were close enough to merge once, so closeness is not asked again) and merge the groups
    Haiku finds."""
    for record in records:
        members = [record["survivor"], *(a["note_id"] for a in record["absorbed"])]
        by_folder: dict[str, list[str]] = {}
        for member in members:
            by_folder.setdefault(note_folder(member), []).append(member)
        for same in by_folder.values():
            if len(same) < 2:
                continue
            with held(places.lock):
                notes = load_notes(places.projects_root)
                subset = {i: notes[i] for i in same if i in notes}
                if len(subset) < 2:
                    continue
                run = plan(subset, places, None, "same-folder part of an undone merge",
                           every_pair=True)
                apply_plan(run, subset, places)
                run.log(places)
            split.runs.append(run)
            split.remerged += run.merges


# --------------------------------------------------------------------------- history


@dataclass(frozen=True)
class MergeSummary:
    merge_id: str
    ts: str
    survivor: str
    absorbed: list[str]
    relation: str
    trigger: str
    undone: bool


@dataclass(frozen=True)
class DedupeHistory:
    merges: list[MergeSummary]
    """Newest first."""
    contradictions: list[Contradiction]
    """Open ones, newest first."""

    @property
    def notes_merged(self) -> int:
        return sum(len(m.absorbed) for m in self.merges if not m.undone)

    @property
    def merges_kept(self) -> int:
        return sum(1 for m in self.merges if not m.undone)


def history(dedupe_dir: Path) -> DedupeHistory:
    places = DedupePlaces(dedupe_dir=dedupe_dir)
    merges, undone = merge_records(places)
    return DedupeHistory(
        merges=[MergeSummary(merge_id=m["merge_id"], ts=m["ts"], survivor=m["survivor"],
                             absorbed=[a["note_id"] for a in m["absorbed"]],
                             relation=m["relation"], trigger=m["trigger"],
                             undone=m["merge_id"] in undone) for m in reversed(merges)],
        contradictions=open_contradictions(places))


# --------------------------------------------------------------------------- reports


def short(note_id: str) -> str:
    """A note id as folder/file without the memory segment, e.g. -home-alice/x.md."""
    return note_id.replace("/memory/", "/")


def render_plan(run: CheckRun, notes: dict[str, MemoryNote], applied: bool) -> str:
    """The pairs judged, the groups merged (or proposed) and skipped, contradictions, and
    model calls and cost."""
    lines = [f"{run.notes} notes; {run.pairs} close pairs judged; "
             f"{run.usage.calls} Haiku calls, {run.usage.cached} from cache, "
             f"${run.usage.cost_usd:.3f}; {len(run.failures)} failed"]
    groups = [g for g in run.groups if not g.skipped]
    absorbed = sum(len(g.absorbed) for g in groups)
    lines += ["", f"{'MERGED' if applied else 'WOULD MERGE'}: {len(groups)} groups, "
              f"{absorbed} notes absorbed ({run.notes} -> {run.notes - absorbed} notes)"]
    for group in groups:
        lines.append(f"  keep {short(group.survivor)}  ({group.relation.value})")
        lines += [f"    absorb {short(a)}" for a in group.absorbed]
        lines += [f"      {v.relation.value}: {Path(v.pair.older).name} ~ "
                  f"{Path(v.pair.newer).name}: {v.reason}" for v in group.verdicts]
    skipped = [g for g in run.groups if g.skipped]
    if skipped:
        lines += ["", f"LEFT ALONE: {len(skipped)} groups"]
        for group in skipped:
            lines.append(f"  {', '.join(short(m) for m in group.members)}: {group.skipped}")
    contradictions = [v for v in run.verdicts if v.relation is Relation.CONTRADICTION]
    lines += ["", f"CONTRADICTIONS: {len(contradictions)} pairs "
              f"({'marked disputed' if applied else 'would be marked disputed'}, not merged)"]
    lines += [f"  {short(v.pair.older)} vs {short(v.pair.newer)}: {v.reason}"
              for v in contradictions]
    apart = [(v, ruled_apart(notes[v.pair.older], notes[v.pair.newer])) for v in run.verdicts
             if v.relation.merges and v.pair.older in notes and v.pair.newer in notes]
    apart = [(v, why) for v, why in apart if why]
    if apart:
        lines += ["", f"KEPT APART BY RULE: {len(apart)} pairs Haiku would merge"]
        lines += [f"  {short(v.pair.older)} ~ {short(v.pair.newer)}: {why}" for v, why in apart]
    distinct = [v for v in run.verdicts if v.relation is Relation.DISTINCT]
    lines += ["", f"DISTINCT: {len(distinct)} close pairs judged different"]
    lines += [f"  {v.pair.closeness if v.pair.closeness is not None else '-'} "
              f"kw {v.pair.keywords:.2f}  {short(v.pair.older)} ~ {short(v.pair.newer)}: "
              f"{v.reason}" for v in distinct]
    if run.failures:
        lines += ["", "FAILED"] + [f"  {key}: {error}" for key, error in run.failures.items()]
    return "\n".join(lines)


def render_history(found: DedupeHistory, limit: int | None = None) -> str:
    merges = found.merges[:limit] if limit else found.merges
    lines = [f"{found.merges_kept} merges ({found.notes_merged} notes absorbed), "
             f"{sum(1 for m in found.merges if m.undone)} undone; "
             f"{len(found.contradictions)} contradictions open"]
    if merges:
        lines += ["", "MERGES (newest first; undo with mem dedupe --undo <id>)"]
        for m in merges:
            lines.append(f"  {m.merge_id}  {m.ts[:16].replace('T', ' ')}  keep "
                         f"{short(m.survivor)}{'  (undone)' if m.undone else ''}")
            lines += [f"      absorbed {short(a)}" for a in m.absorbed]
    if found.contradictions:
        lines += ["", "OPEN CONTRADICTIONS (both notes paste with a Disputed line)"]
        for c in found.contradictions:
            lines.append(f"  {short(c.notes[0])} vs {short(c.notes[1])}: {c.reason}")
    return "\n".join(lines)
