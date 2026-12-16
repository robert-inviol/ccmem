"""Memory recall hook for Claude Code.

    .venv/bin/python -m ccmem.hook < hook-input.json

Reads one hook input object from stdin and handles SessionStart, UserPromptSubmit,
PreToolUse, PostToolUse and SessionEnd. On PreToolUse, before a commit, push, merge, PR
review, posted message or deploy, it pastes the user's words and rules about that action
(ccmem.reminders). On UserPromptSubmit and the main thread's PostToolUse it searches the shadow
index with the Q2 cue (the session's last prompt plus its last five tool events) and
appends the best candidates to STATE_DIR/shadow.jsonl. Prompts that are only harness text
(task notifications, agent messages, system reminders) are not cues. On SessionEnd it asks
the session-end job (ccmem.jobs) to redact the session's own transcripts, which appends the
outcome to STATE_DIR/redaction.jsonl. Slow work all runs in those jobs.

Search: the candidates are the documents found by the keyword-and-name search of the typed
prompt, the meaning search of the typed prompt in the resident service
(ccmem.meaning_service), and the keyword-and-name search of the prompt plus tool events.

Scoring: every pasteable unit of every candidate (a memory note's card, or each item of a
session summary) gets one probability of helping with this prompt (ccmem.relevance), from
its meaning similarity and its document's, keyword strength, name matches in the prompt or
only in tool calls, age, its kind, and its usefulness record (ccmem.usefulness). When the
service does not answer, the keyword-and-name model scores the units and the event is
logged with the meaning search marked down.

Injection: each UserPromptSubmit and PostToolUse run prints hook JSON whose
additionalContext holds every unit that clears the paste rule: not shown before in this
context window, from another session, at or above the probability bar, in scope for the
cue, and not far below the best unit for the cue. Out of scope are open threads, summary
items about tickets or PRs the cue does not name, notes from another project's folder with
no name match, units with no name match that are not close in meaning to a short prompt, and
units the last sessions only ignored; of one past session, only the best few items paste.
Of memory notes that are near copies of each other in meaning
(ccmem.near_copies), or of a note already in context, only one pastes, the one in the
session's own project folder first; of summary items that are near copies, only the newest
session's. A summary item found to restate a memory note (ccmem.restated) gives way to the
note, which pastes in its place when it fell only below the bar. Units go in best first and whole while the paste stays under
the safety ceiling. A memory note pastes as its card (ccmem.cards) and its file path; a
session summary as its header and only the items that cleared; a unit found wrong before
carries its dispute. With CCM_INJECT=0 in the environment the hook only logs (shadow
mode). SessionStart, UserPromptSubmit and a Write or Edit of a memory note rebuild the
notes index in the background when a note changed, then write cards and check new or
changed notes for duplicates and contradictions.
"""

from __future__ import annotations

import time

_STARTED = time.perf_counter()

import fcntl  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import secrets  # noqa: E402
import sys  # noqa: E402
from collections.abc import Collection, Iterator, Mapping, Sequence  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from dataclasses import asdict, dataclass, field  # noqa: E402
from datetime import UTC, date, datetime  # noqa: E402
from enum import StrEnum  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402
from ccmem.local_zone import LOCAL_ZONE  # noqa: E402

from ccmem.activity import Activity, append_jsonl, local_now, log_activity  # noqa: E402
from ccmem import jobs  # noqa: E402
from ccmem import meaning as meaning_search  # noqa: E402
from ccmem import usefulness as usefulness_store  # noqa: E402
from ccmem.cards import CARDS_DIR, Card, CardStatus, card_status, read_card  # noqa: E402
from ccmem.entities import work_items  # noqa: E402
from ccmem.lexical import LexicalHit, LexicalIndex, cue_text, lexical_search, query_words  # noqa: E402
from ccmem.meaning import MeaningDown, MeaningHit, MeaningResult, item_key  # noqa: E402
from ccmem.near_copies import NoteVectors, item_closeness, item_vectors  # noqa: E402
from ccmem.restated import RESTATED_PATH, restated_notes  # noqa: E402
from ccmem.paths import (  # noqa: E402
    MEMORY_INDEX_FILENAME,
    PROJECTS_ROOT,
    SHADOW_INDEX_PATH,
    STATE_DIR,
    VECTORS_PATH,
    note_id_for,
)
from ccmem.episodes_store import EPISODE_FOLDER, EPISODES_DIR, session_id_of_document  # noqa: E402
from ccmem.prompts import human_text  # noqa: E402
from ccmem.redact import redact_text  # noqa: E402
from ccmem.relevance import (  # noqa: E402
    ITEM_UNIT_MARK,
    RelevanceWeights,
    Score,
    Signals,
    UnitKind,
    is_item_unit,
    item_unit_id,
    load_weights,
    reasons,
    score,
)
from ccmem.tool_events import TOOL_EVENTS_IN_CUE, summarise_tool_use  # noqa: E402
from ccmem.types import Cue, Representation  # noqa: E402
from ccmem.usefulness import NEUTRAL, Dispute, Usefulness, usefulness_of  # noqa: E402

CUE_LOG_CHARS = 600
MAIN_CONTEXT = "main"
SESSIONS_DIR = STATE_DIR / "sessions"
SHADOW_LOG = STATE_DIR / "shadow.jsonl"
REDACTION_LOG = STATE_DIR / "redaction.jsonl"
CONTEXT_RESET_SOURCES = frozenset({"clear", "compact"})
"""SessionStart sources after which earlier notes are no longer in the context window."""
HARNESS_PROMPT_COUNT = "UserPromptSubmit (harness)"
SUBAGENT_TOOL_COUNT = "PostToolUse (subagent, not searched)"
"""Session event counter for prompts that held only harness text."""

INJECT_ENV = "CCM_INJECT"
PASTE_SEPARATOR = "\n\n"
SEARCH_POOL = 20
"""Documents each search contributes to the candidates."""
NEAR_COPY_BAR = 0.855
"""Meaning closeness (ccmem.near_copies) at or above which two memory notes count as near
copies at paste time; two summary items count as near copies at the same closeness."""
SIMILARITY_FLOOR_WITHOUT_HITS = 0.5
"""Similarity assumed for a document the meaning search did not return when it returned
fewer documents than it was asked for (it ran out of documents). When it returned a full
list, such a document counts as the lowest similarity returned."""
LOGGED_DOCUMENTS = 5
"""Candidates logged with each search besides the pasted ones."""
LOGGED_ITEMS = 5
"""Summary items logged per candidate besides the pasted ones."""
SHORT_PROMPT_WORDS = 3
"""A typed prompt with at most this many search words is short: one shared word with a
memory says little."""
SHORT_PROMPT_SIMILARITY = 0.70
"""Least meaning similarity a unit with no name match needs to paste on a short prompt;
one-word false matches sat at 0.61 to 0.68."""
SUMMARY_ITEMS_PER_PASTE = 2
SUMMARY_ITEMS_PER_CONTEXT = 3
"""Most items of one past session pasted at once, and into one context window."""
IGNORED_STREAK_LIMIT = 3
"""A unit the latest this many judging sessions only ignored pastes only on a name in the
prompt."""

_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_MEMORY_NOTE_REF = re.compile(r"(?<![\w.-])(-[\w.-]+)/memory/([\w.-]+\.md)(?![\w.*?-])")
_CD_MEMORY_DIR = re.compile(r"\bcd\s+['\"]?[^\s'\";&|]*?(-[\w.-]+)/memory/?['\"]?(?=[\s;&|]|$)")
_BARE_NOTE = re.compile(r"(?<![\w./*?-])([\w-][\w.-]*\.md)(?![\w.*?-])")
_SUMMARY_ITEM = re.compile(r"^- (correction|decision|fact|open thread|dead end): (.*)$")


class HookEvent(StrEnum):
    SESSION_START = "SessionStart"
    USER_PROMPT_SUBMIT = "UserPromptSubmit"
    POST_TOOL_USE = "PostToolUse"
    PRE_TOOL_USE = "PreToolUse"
    SESSION_END = "SessionEnd"


class HookInputError(ValueError):
    pass


# --------------------------------------------------------------------------- state


@dataclass
class SessionState:
    """Per-session state. `contexts` holds the last tool events per context: the main
    session, or a subagent by its agent_id. `logged` holds notes already logged as
    would-inject; `read` holds notes the session read itself; `injected` holds notes the
    hook injected. All three count as in context."""

    session_id: str
    cwd: str
    started: str
    prompt: str = ""
    contexts: dict[str, list[str]] = field(default_factory=dict)
    logged: list[str] = field(default_factory=list)
    read: list[str] = field(default_factory=list)
    injected: list[str] = field(default_factory=list)
    events: dict[str, int] = field(default_factory=dict)
    logged_events: int = 0
    meaning_cache: dict[str, Any] = field(default_factory=dict)
    """The last typed prompt's meaning search: {"prompt": <hash>, "hits": [...]}."""

    def in_context(self) -> set[str]:
        return set(self.logged) | set(self.read) | set(self.injected)

    def reset_context(self) -> None:
        self.logged.clear()
        self.read.clear()
        self.injected.clear()
        self.contexts.clear()

    def mark_read(self, note_ids: list[str]) -> None:
        for note_id in note_ids:
            if note_id not in self.read:
                self.read.append(note_id)

    def add_tool_event(self, context: str, event: str) -> None:
        events = self.contexts.setdefault(context, [])
        events.append(event)
        del events[:-TOOL_EVENTS_IN_CUE]

    def count(self, name: str) -> None:
        self.events[name] = self.events.get(name, 0) + 1


def check_session_id(session_id: str) -> None:
    """Session ids name files, so only plain id characters are accepted."""
    if not _SESSION_ID.match(session_id):
        raise HookInputError("session_id has unexpected characters")


def state_path(session_id: str) -> Path:
    check_session_id(session_id)
    return SESSIONS_DIR / f"{session_id}.json"


@contextmanager
def locked_state(session_id: str, cwd: str) -> Iterator[SessionState]:
    """The session's state under an exclusive lock, written back when the block exits
    without an error. A session with no state file starts empty."""
    path = state_path(session_id)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            state = SessionState(**json.loads(path.read_text()))
        else:
            state = SessionState(session_id=session_id, cwd=cwd, started=local_now())
        yield state
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(state)))
        os.replace(tmp, path)


# --------------------------------------------------------------------------- input


def required_str(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise HookInputError(f"hook input has no string {key!r}")
    return value


def memory_note_id(file_path: str) -> str | None:
    """Note id of a memory note path under PROJECTS_ROOT, None for any other path."""
    path = Path(file_path)
    if not path.is_absolute() or path.suffix != ".md" or path.name == MEMORY_INDEX_FILENAME:
        return None
    try:
        parts = path.relative_to(PROJECTS_ROOT).parts
    except ValueError:
        return None
    if len(parts) != 3 or parts[1] != "memory":
        return None
    return note_id_for(f"{parts[0]}/memory", parts[2])


def existing_note_id(folder: str, filename: str) -> str | None:
    """Note id of PROJECTS_ROOT/<folder>/memory/<filename> when that note exists."""
    path = PROJECTS_ROOT / folder / "memory" / filename
    note_id = memory_note_id(str(path))
    return note_id if note_id and path.is_file() else None


def notes_named_in_command(command: str) -> list[str]:
    """Existing memory notes a shell command names: by a path ending in
    <folder>/memory/<note>.md, or by a bare <note>.md after `cd` into a memory folder.
    Listing or searching a folder without naming a note names nothing."""
    named = [_MEMORY_NOTE_REF.findall(command)]
    for folder in _CD_MEMORY_DIR.findall(command):
        named.append([(folder, filename) for filename in _BARE_NOTE.findall(command)])
    note_ids: list[str] = []
    for pairs in named:
        for folder, filename in pairs:
            note_id = existing_note_id(folder, filename)
            if note_id and note_id not in note_ids:
                note_ids.append(note_id)
    return note_ids


def notes_read_by_tool(tool_name: str, tool_input: dict[str, Any]) -> list[str]:
    """Memory notes a tool call puts in context: a Read of a note, a Grep or Glob whose
    path is a note, or a Bash command that names one."""
    match tool_name:
        case "Read":
            candidates = [tool_input.get("file_path")]
        case "Grep":
            candidates = [tool_input.get("path")]
        case "Glob":
            candidates = [tool_input.get("path"), tool_input.get("pattern")]
        case "Bash":
            return notes_named_in_command(str(tool_input.get("command", "")))
        case _:
            return []
    note_ids = []
    for candidate in candidates:
        note_id = memory_note_id(candidate) if isinstance(candidate, str) else None
        if note_id and note_id not in note_ids:
            note_ids.append(note_id)
    return note_ids


def tool_event_line(tool_name: str, tool_input: Any) -> str:
    summary = summarise_tool_use(tool_name, tool_input if isinstance(tool_input, dict) else {})
    return redact_text(summary).text


# -------------------------------------------------------------------------- search


def local_date_of_mtime(path: Path) -> date:
    return datetime.fromtimestamp(path.stat().st_mtime, LOCAL_ZONE).date()


def episode_date(as_of: str) -> date | None:
    """Local date of an episode's last transcript line, None when it has none."""
    try:
        moment = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment.astimezone(LOCAL_ZONE).date()


def today() -> date:
    return datetime.now(LOCAL_ZONE).date()


def dated(day: date) -> str:
    """Like `2026-11-28 (1 day ago)`."""
    days = (today() - day).days
    age = "today" if days <= 0 else "1 day ago" if days == 1 else f"{days} days ago"
    return f"{day.isoformat()} ({age})"


class SkipReason(StrEnum):
    """Why a matched unit was not pasted, in plain words."""

    ALREADY_SHOWN = "already shown"
    TOO_WEAK = "below the paste bar"
    FAR_BELOW_BEST = "far below the best match"
    OWN_SESSION = "from this session"
    NOTE_GONE = "note file gone"
    NO_ROOM = "no room left under the paste ceiling"
    NEAR_COPY = "a near copy of a note pasted with it or already in context"
    NEAR_COPY_ITEM = "a near copy of a newer summary item pasted with it or already in context"
    RESTATES_NOTE = "restates a memory note"
    PASTING_OFF = "pasting is off"
    ITEMS_NOT_LOGGED = "which summary items were pasted was not logged"
    OPEN_THREAD = "an open thread: status, not a lesson"
    OTHER_WORK = "names a ticket or PR this session is not on"
    OTHER_PROJECT = "a note from another project with no name match"
    SHORT_PROMPT = "a short prompt with no name match, and not close in meaning"
    KEEPS_BEING_IGNORED = "only ignored by the last sessions it was pasted into"
    SUMMARY_FULL = "enough items of its session pasted already"


@dataclass(frozen=True)
class Paste:
    """The text pasted for one document; card says whether a memory note had a card for its
    current text, None for a session summary."""

    text: str
    card: CardStatus | None


@dataclass(frozen=True)
class SummaryItem:
    kind: str
    text: str

    @property
    def line(self) -> str:
        return f"- {self.kind}: {self.text}"


def summary_items(body: str) -> list[SummaryItem]:
    """The items of a session-summary document, in document order. A line that does not
    start an item continues the one before it."""
    items: list[SummaryItem] = []
    for line in body.splitlines():
        match = _SUMMARY_ITEM.match(line)
        if match:
            items.append(SummaryItem(kind=match.group(1), text=match.group(2).strip()))
        elif items and line.strip():
            last = items[-1]
            items[-1] = SummaryItem(kind=last.kind, text=f"{last.text} {line.strip()}")
    return items


def entities_named(item: SummaryItem, entity_hits: Sequence[str]) -> int:
    """How many matched cue entities ("kind:value") the item names."""
    lowered = item.text.lower()
    return sum(1 for entity in entity_hits
               if (value := entity.partition(":")[2].lower()) and value in lowered)


def named_entities(entity_hits: Sequence[str]) -> list[str]:
    """Matched entities other than people: a person matches too many documents."""
    return [entity for entity in entity_hits if not entity.startswith("person:")]


# ------------------------------------------------------------------ documents and units


@dataclass(frozen=True)
class NoteSource:
    """A memory note as the hook pastes it."""

    note_id: str
    path: Path
    description: str
    card: Card | None
    card_state: CardStatus
    day: date

    @property
    def kind(self) -> UnitKind:
        if self.card is None or self.card_state is not CardStatus.CURRENT:
            return UnitKind.NO_CARD
        return UnitKind(self.card.kind)


@dataclass(frozen=True)
class SummarySource:
    """A session-summary document as the hook pastes it."""

    doc_id: str
    session_id: str
    title: str
    day: date
    items: list[SummaryItem]


DocumentSource = NoteSource | SummarySource


def document_source(index: LexicalIndex, doc_id: str) -> DocumentSource | SkipReason:
    """What the hook needs to paste a document, or NOTE_GONE when the note file is gone,
    the summary has no date, or the document left the index."""
    row = index.db.execute("SELECT name, description, as_of, body FROM note WHERE id = ?",
                           (doc_id,)).fetchone()
    if row is None:
        return SkipReason.NOTE_GONE
    name, description, as_of, body = row
    session_id = session_id_of_document(doc_id)
    if session_id is not None:
        day = episode_date(as_of or "")
        if day is None:
            return SkipReason.NOTE_GONE
        return SummarySource(doc_id=doc_id, session_id=session_id, title=name, day=day,
                             items=summary_items(body))
    path = PROJECTS_ROOT / doc_id
    if not path.is_file():
        return SkipReason.NOTE_GONE
    card = read_card(CARDS_DIR, doc_id)
    return NoteSource(note_id=doc_id, path=path, description=description or "", card=card,
                      card_state=card_status(card, path.read_text(encoding="utf-8")),
                      day=local_date_of_mtime(path))


def note_body(source: NoteSource) -> str:
    about = source.description.strip() or "the note has no description"
    match source.card_state:
        case CardStatus.CURRENT:
            assert source.card is not None
            return source.card.card + (f"\nCheck: {source.card.check}"
                                       if source.card.check else "")
        case CardStatus.MISSING:
            return f"(no card yet) {about}"
        case CardStatus.STALE:
            return f"(no card for the note's latest change yet) {about}"


def note_text(source: NoteSource, dispute: Dispute | None = None) -> str:
    """The note's card and check, or its description labelled as such when the note has no
    card for its current text, between a dated header and the note's file path; a dispute
    from the usefulness record follows the card."""
    disputed = f"\n{dispute.line()}" if dispute else ""
    return (f"[memory recall: {source.path.name}, written {dated(source.day)}]\n"
            f"{note_body(source)}{disputed}\n[full note: {source.path}]")


def item_text(item: SummaryItem, dispute: Dispute | None = None) -> str:
    return item.line + (f"\n  {dispute.line()}" if dispute else "")


def summary_text(source: SummarySource, item_texts: Sequence[str]) -> str:
    """A dated header, the given item lines and the command that shows the whole session."""
    return "\n".join([f'[memory recall: past session "{source.title}", {dated(source.day)}]',
                      *item_texts, f"[that session: `mem session {source.session_id}`]"])


@dataclass(frozen=True)
class UnitCandidate:
    """One pasteable unit for one cue: a note's card or a summary item, with its signals,
    its probability of helping and the reasons for it."""

    unit_id: str
    doc_id: str
    signals: Signals
    score: Score
    item: SummaryItem | None = None
    dispute: Dispute | None = None
    ignored_streak: int = 0

    @property
    def probability(self) -> float:
        return self.score.probability

    @property
    def kind(self) -> UnitKind:
        return self.signals.kind

    @property
    def has_name_match(self) -> bool:
        """A summary item names a ticket, PR or name matched in the cue; for a note, one
        matches at all."""
        if self.item is not None:
            return self.signals.item_names_match
        return (self.signals.name_in_prompt or self.signals.name_in_tools_only
                or self.signals.names_matched > 0)

    @property
    def similarity(self) -> float | None:
        """The closer of the unit's and its document's meaning similarity."""
        found = [s for s in (self.signals.unit_similarity, self.signals.document_similarity)
                 if s is not None]
        return max(found, default=None)

    def reasons(self) -> list[str]:
        return reasons(self.score, self.signals)


@dataclass(frozen=True)
class DocumentMatch:
    """A candidate document and how each search found it."""

    doc_id: str
    prompt_hit: LexicalHit | None
    cue_hit: LexicalHit | None
    meaning: MeaningHit | None

    @property
    def entity_hits(self) -> tuple[str, ...]:
        if self.cue_hit is not None:
            return self.cue_hit.entity_hits
        return self.prompt_hit.entity_hits if self.prompt_hit is not None else ()


@dataclass(frozen=True)
class SearchedCue:
    """The candidate documents for a cue and the word counts their keyword scores are per."""

    documents: list[DocumentMatch]
    prompt_terms: int
    cue_terms: int
    similarity_floor: float
    prompt_words: frozenset[str] = frozenset()


def candidate_documents(index: LexicalIndex, cue: Cue, result: MeaningResult | None,
                        hidden: Collection[str]) -> SearchedCue:
    """Every document the keyword-and-name search of the typed prompt, the meaning search
    of the typed prompt, or the keyword-and-name search of the prompt plus tool calls found,
    SEARCH_POOL from each. Documents in hidden are left out."""
    cue_hits = [h for h in lexical_search(index, cue, Representation.R1_BODY, SEARCH_POOL)
                if h.note_id not in hidden]
    if not cue.prompt:
        prompt_hits: list[LexicalHit] = []
    elif cue.tool_events:
        prompt_hits = [h for h in lexical_search(index, Cue(prompt=cue.prompt),
                                                 Representation.R1_BODY, SEARCH_POOL)
                       if h.note_id not in hidden]
    else:
        prompt_hits = list(cue_hits)
    meaning_hits = ([h for h in result.hits if h.doc_id not in hidden][:SEARCH_POOL]
                    if result is not None else [])
    by_prompt = {h.note_id: h for h in prompt_hits}
    by_cue = {h.note_id: h for h in cue_hits}
    by_meaning = {h.doc_id: h for h in meaning_hits}
    order = dict.fromkeys([*by_prompt, *by_meaning, *by_cue])
    returned = [h.similarity for h in result.hits] if result is not None else []
    full_list = len(returned) >= meaning_search.SEARCH_DOCUMENTS
    return SearchedCue(
        documents=[DocumentMatch(doc_id, by_prompt.get(doc_id), by_cue.get(doc_id),
                                 by_meaning.get(doc_id)) for doc_id in order],
        prompt_terms=len(query_words(cue_text(Cue(prompt=cue.prompt)))) if cue.prompt else 0,
        cue_terms=len(query_words(cue_text(cue))),
        similarity_floor=min(returned) if full_list else SIMILARITY_FLOOR_WITHOUT_HITS,
        prompt_words=frozenset(query_words(cue_text(Cue(prompt=cue.prompt)))))


def shared_words(item: SummaryItem | None, prompt_words: frozenset[str]) -> float:
    if item is None or not prompt_words:
        return 0.0
    return len(prompt_words.intersection(query_words(item.text))) / len(prompt_words)


@dataclass(frozen=True)
class ItemPlace:
    """Where a summary item stands among its document's items."""

    best_similarity: float | None
    rank: int | None
    items: int


def unit_signals(match: DocumentMatch, searched: SearchedCue, kind: UnitKind, day: date,
                 unit_similarity: float | None, item: SummaryItem | None,
                 usefulness: Usefulness, place: ItemPlace | None = None) -> Signals:
    prompt, whole = match.prompt_hit, match.cue_hit
    in_prompt = bool(prompt and prompt.strong_tier)
    names = named_entities(match.entity_hits)
    item_named = bool(item and entities_named(item, names))
    return Signals(
        kind=kind,
        keyword_strength=(prompt.bm25 / searched.prompt_terms
                          if prompt and searched.prompt_terms else 0.0),
        cue_keyword_strength=whole.bm25 / searched.cue_terms if whole and searched.cue_terms
        else 0.0,
        name_in_prompt=in_prompt,
        name_in_tools_only=bool(whole and whole.strong_tier and not in_prompt
                                and (item is None or item_named)),
        names_matched=len(names),
        item_names_match=item_named,
        item_shared_words=shared_words(item, searched.prompt_words),
        age_days=float((today() - day).days),
        unit_similarity=unit_similarity,
        document_similarity=match.meaning.similarity if match.meaning else None,
        best_item_similarity=place.best_similarity if place else None,
        item_rank=place.rank if place else None,
        document_items=place.items if place else 0,
        usefulness=usefulness.log_odds)


def document_units(match: DocumentMatch, source: DocumentSource, searched: SearchedCue,
                   weights: RelevanceWeights, with_meaning: bool,
                   records: Mapping[str, Usefulness]) -> list[UnitCandidate]:
    """The units of one document, each scored: a note's card, or every summary item."""

    item_similarity = match.meaning.item_similarity if match.meaning else {}
    ordered = sorted(item_similarity.values(), reverse=True)

    def scored(unit_id: str, kind: UnitKind, similarity: float | None,
               item: SummaryItem | None, items: int = 0) -> UnitCandidate:
        record = records.get(unit_id, NEUTRAL)
        place = (ItemPlace(best_similarity=ordered[0] if ordered else None,
                           rank=ordered.index(similarity) if similarity in ordered else None,
                           items=items) if item is not None else None)
        signals = unit_signals(match, searched, kind, source.day, similarity, item, record,
                               place)
        return UnitCandidate(unit_id=unit_id, doc_id=match.doc_id, signals=signals,
                             score=score(signals, weights, with_meaning,
                                         searched.similarity_floor),
                             item=item, dispute=record.dispute,
                             ignored_streak=record.ignored_streak)

    if isinstance(source, NoteSource):
        card_similarity = match.meaning.card_similarity if match.meaning else None
        return [scored(match.doc_id, source.kind, card_similarity, None)]
    units: dict[str, UnitCandidate] = {}
    for item in source.items:
        unit_id = item_unit_id(source.session_id, item.line)
        if unit_id not in units:
            units[unit_id] = scored(unit_id, UnitKind(item.kind),
                                    item_similarity.get(item_key(item.line)), item,
                                    len(source.items))
    return list(units.values())


def unit_ids_of(source: DocumentSource) -> list[str]:
    if isinstance(source, NoteSource):
        return [source.note_id]
    return [item_unit_id(source.session_id, item.line) for item in source.items]


# --------------------------------------------------------------------------- choosing


@dataclass
class RecallCandidate:
    """One candidate document: its scored units, what became of each (None when pasted),
    and the text pasted for it."""

    match: DocumentMatch
    units: list[UnitCandidate]
    decisions: dict[str, SkipReason | None] = field(default_factory=dict)
    text: str | None = None
    skipped: SkipReason | None = None
    """Why nothing of the document was pasted; None when something was."""
    card: CardStatus | None = None
    """For a pasted memory note, whether it had a card for its current text."""
    bar: float = 0.0
    paste_order: int | None = None
    """Position of the document in the paste."""

    @property
    def doc_id(self) -> str:
        return self.match.doc_id

    @property
    def probability(self) -> float:
        return max((unit.probability for unit in self.units), default=0.0)

    @property
    def best_unit(self) -> UnitCandidate | None:
        return max(self.units, key=lambda unit: unit.probability, default=None)

    @property
    def similarity(self) -> float | None:
        return self.match.meaning.similarity if self.match.meaning else None

    @property
    def passes_gate(self) -> bool:
        return self.probability >= self.bar

    @property
    def pasted_units(self) -> list[UnitCandidate]:
        return sorted((unit for unit in self.units
                       if unit.unit_id in self.decisions and self.decisions[unit.unit_id] is None),
                      key=lambda unit: -unit.probability)

    @property
    def hit(self) -> LexicalHit:
        """The document as a ranked hit: its best unit's probability is its score."""
        lexical = self.match.cue_hit or self.match.prompt_hit
        return LexicalHit(note_id=self.doc_id, score=self.probability,
                          entity_hits=self.match.entity_hits,
                          strong_tier=bool(lexical and lexical.strong_tier),
                          bm25=lexical.bm25 if lexical else 0.0)


@dataclass(frozen=True)
class CueScope:
    """What a unit is checked against besides its probability: the session's own project
    folder, how many search words the typed prompt has, and the tickets and PRs the cue
    names."""

    own_folder: str | None = None
    prompt_words: int = SHORT_PROMPT_WORDS + 1
    work_items: frozenset[str] = frozenset()


def covers_session(note_folder: str, own_folder: str) -> bool:
    """Whether a memory folder is the session's own or that of a directory above the
    session's, such as the home directory's, whose notes hold for every project under it."""
    note_root = note_folder.removesuffix("/memory")
    own_root = own_folder.removesuffix("/memory")
    return own_root == note_root or own_root.startswith(f"{note_root}-")


def out_of_scope(unit: UnitCandidate, scope: CueScope) -> SkipReason | None:
    """Why a unit is not for this cue whatever its probability, or None. Open threads are
    status; an item about tickets or PRs the cue does not name is another piece of work; a
    note from another project's folder needs a name match; on a short prompt, a unit with no
    name match needs to be close in meaning; a unit the last sessions only ignored needs a
    name in the prompt."""
    if unit.kind is UnitKind.OPEN_THREAD:
        return SkipReason.OPEN_THREAD
    if unit.item is not None:
        named = work_items(unit.item.text)
        if named and not named & scope.work_items:
            return SkipReason.OTHER_WORK
    elif (scope.own_folder is not None and is_note_id(unit.doc_id)
          and not covers_session(unit.doc_id.rpartition("/")[0], scope.own_folder)
          and not unit.has_name_match):
        return SkipReason.OTHER_PROJECT
    if (scope.prompt_words <= SHORT_PROMPT_WORDS and not unit.has_name_match
            and (unit.similarity or 0.0) < SHORT_PROMPT_SIMILARITY):
        return SkipReason.SHORT_PROMPT
    if unit.ignored_streak >= IGNORED_STREAK_LIMIT and not unit.signals.name_in_prompt:
        return SkipReason.KEEPS_BEING_IGNORED
    return None


def shown_items_by_session(shown: Collection[str]) -> dict[str, int]:
    """How many summary items of each past session are in context."""
    counts: dict[str, int] = {}
    for unit_id in shown:
        if is_item_unit(unit_id):
            session = unit_id.partition(ITEM_UNIT_MARK)[0].removeprefix(f"{EPISODE_FOLDER}/")
            counts[session] = counts.get(session, 0) + 1
    return counts


def limit_summary_items(units: Sequence[UnitCandidate],
                        decisions: dict[str, SkipReason | None], shown: Collection[str]) -> None:
    """Keep the best SUMMARY_ITEMS_PER_PASTE chosen items of each past session, fewer when
    the context already holds items of it, up to SUMMARY_ITEMS_PER_CONTEXT; turn the rest
    into SUMMARY_FULL."""
    in_context = shown_items_by_session(shown)
    by_session: dict[str, list[UnitCandidate]] = {}
    for unit in units:
        session = session_id_of_document(unit.doc_id)
        if session is not None and unit.unit_id in decisions and decisions[unit.unit_id] is None:
            by_session.setdefault(session, []).append(unit)
    for session, chosen in by_session.items():
        room = max(0, min(SUMMARY_ITEMS_PER_PASTE,
                          SUMMARY_ITEMS_PER_CONTEXT - in_context.get(session, 0)))
        chosen.sort(key=lambda unit: (-unit.probability, unit.unit_id))
        for unit in chosen[room:]:
            decisions[unit.unit_id] = SkipReason.SUMMARY_FULL


def choose_units(units: Sequence[UnitCandidate], shown: Collection[str], session_id: str,
                 weights: RelevanceWeights, inject: bool, with_meaning: bool = True,
                 scope: CueScope = CueScope()) -> dict[str, SkipReason | None]:
    """Which units clear the paste rule (None) and why each other unit does not. A unit is
    pasted when it was not shown before in this context, comes from another session,
    reaches the probability bar, is in scope for the cue (out_of_scope), and is not far
    below the best in-scope unit for this cue; of each past session, only the best few items paste
    (limit_summary_items). The best unit counts whether or not it was shown already, so
    the units below it do not move up once it has been pasted."""
    decisions: dict[str, SkipReason | None] = {}
    eligible: list[UnitCandidate] = []
    in_scope = [unit for unit in units if session_id_of_document(unit.doc_id) != session_id
                and out_of_scope(unit, scope) is None]
    for unit in units:
        if not inject:
            decisions[unit.unit_id] = SkipReason.PASTING_OFF
        elif unit.unit_id in shown or unit.doc_id in shown:
            decisions[unit.unit_id] = SkipReason.ALREADY_SHOWN
        elif session_id_of_document(unit.doc_id) == session_id:
            decisions[unit.unit_id] = SkipReason.OWN_SESSION
        else:
            eligible.append(unit)
    best = max((unit.probability for unit in in_scope), default=0.0)
    bar = weights.bar_for(with_meaning)
    for unit in eligible:
        if unit.probability < bar:
            decisions[unit.unit_id] = SkipReason.TOO_WEAK
        elif (reason := out_of_scope(unit, scope)) is not None:
            decisions[unit.unit_id] = reason
        elif unit.probability < weights.relative * best:
            decisions[unit.unit_id] = SkipReason.FAR_BELOW_BEST
        else:
            decisions[unit.unit_id] = None
    limit_summary_items(units, decisions, shown)
    return decisions


def memory_folder_of(cwd: str) -> str:
    """The memory folder of sessions started in cwd: Claude Code names a project folder
    after its directory with every character other than a letter or digit as a dash."""
    return re.sub(r"[^A-Za-z0-9]", "-", cwd) + "/memory"


def session_memory_folder(payload: dict[str, Any], cwd: str) -> str:
    """The memory folder of the session's project: the folder its transcript is in, which
    Claude Code names after the directory the session started in; from cwd when the hook
    input has no transcript path."""
    transcript = Path(str(payload.get("transcript_path") or ""))
    if transcript.parent.parent == PROJECTS_ROOT:
        return f"{transcript.parent.name}/memory"
    return memory_folder_of(cwd)


def is_note_id(doc_id: str) -> bool:
    return "#" not in doc_id and session_id_of_document(doc_id) is None


def drop_near_copies(candidates: Sequence[RecallCandidate], shown: Collection[str],
                     own_folder: str | None, vectors_path: Path) -> None:
    """Turn the decision for a chosen memory note into NEAR_COPY when it is a near copy of
    a note already in context or of a note kept before it. Notes in own_folder are
    considered first, then by probability, so a set of near copies keeps the session's own
    project's note."""
    chosen = [c for c in candidates if is_note_id(c.doc_id)
              and c.decisions.get(c.doc_id, SkipReason.TOO_WEAK) is None]
    if not chosen:
        return
    in_context = sorted(doc_id for doc_id in shown if is_note_id(doc_id))
    vectors = NoteVectors.load(vectors_path, {c.doc_id for c in chosen} | set(in_context))
    chosen.sort(key=lambda c: (own_folder is None or not c.doc_id.startswith(f"{own_folder}/"),
                               -c.probability, c.doc_id))
    kept: list[str] = []
    for candidate in chosen:
        if any((vectors.closeness(candidate.doc_id, other) or 0.0) >= NEAR_COPY_BAR
               for other in (*in_context, *kept)):
            candidate.decisions[candidate.doc_id] = SkipReason.NEAR_COPY
        else:
            kept.append(candidate.doc_id)


RESTATED_NOTE_STANDS_IN = frozenset({SkipReason.TOO_WEAK, SkipReason.FAR_BELOW_BEST})
"""Why a note was left out that still lets it paste in place of an item restating it."""


def drop_restated_items(units: Sequence[UnitCandidate],
                        decisions: dict[str, SkipReason | None],
                        restated: Mapping[str, str], projects_root: Path) -> None:
    """Turn the decision for a chosen summary item into RESTATES_NOTE when it restates a
    memory note still on disk (restated, item to note id); the note pastes instead when
    it is a candidate left out only for its probability."""
    for unit in units:
        note_id = restated.get(unit.unit_id)
        if (unit.item is None or note_id is None or decisions.get(unit.unit_id) is not None
                or unit.unit_id not in decisions or not (projects_root / note_id).is_file()):
            continue
        decisions[unit.unit_id] = SkipReason.RESTATES_NOTE
        if decisions.get(note_id) in RESTATED_NOTE_STANDS_IN:
            decisions[note_id] = None


def drop_near_copy_items(units: Sequence[UnitCandidate],
                         decisions: dict[str, SkipReason | None], shown: Collection[str],
                         session_days: Mapping[str, date], vectors_path: Path) -> None:
    """Turn the decision for a chosen summary item into NEAR_COPY_ITEM when it is a near copy
    of an item already in context or of an item kept before it. Items of newer sessions
    (session_days, by document id) are considered first, so a set of near copies keeps the
    newest session's item."""
    chosen = [unit for unit in units if unit.item is not None
              and unit.unit_id in decisions and decisions[unit.unit_id] is None]
    in_context = sorted(unit_id for unit_id in shown if is_item_unit(unit_id))
    if not chosen or len(chosen) + len(in_context) < 2:
        return
    vectors = item_vectors(vectors_path, {unit.unit_id for unit in chosen} | set(in_context))
    chosen.sort(key=lambda unit: (-session_days[unit.doc_id].toordinal(), -unit.probability,
                                  unit.unit_id))
    kept: list[str] = []
    for unit in chosen:
        if any((item_closeness(vectors, unit.unit_id, other) or 0.0) >= NEAR_COPY_BAR
               for other in (*in_context, *kept)):
            decisions[unit.unit_id] = SkipReason.NEAR_COPY_ITEM
        else:
            kept.append(unit.unit_id)


def document_text(source: DocumentSource, units: Sequence[UnitCandidate]) -> str:
    """The paste for a document from its chosen units, best first."""
    if isinstance(source, NoteSource):
        return note_text(source, units[0].dispute if units else None)
    return summary_text(source, [item_text(unit.item, unit.dispute) for unit in units
                                 if unit.item is not None])


def fill_paste(candidates: Sequence[RecallCandidate], sources: Mapping[str, DocumentSource],
               ceiling: int) -> None:
    """Paste the chosen units best first, whole, while the whole paste stays within ceiling
    characters; from the first unit that does not fit on, nothing more is pasted. Sets each
    candidate's text and turns decisions for units left out into NO_ROOM."""
    chosen = sorted(((unit, candidate) for candidate in candidates for unit in candidate.units
                     if candidate.decisions.get(unit.unit_id, SkipReason.TOO_WEAK) is None),
                    key=lambda entry: (-entry[0].probability, entry[0].unit_id))
    kept: dict[str, list[UnitCandidate]] = {}
    full = False
    for unit, candidate in chosen:
        if not full:
            trial = {**kept, candidate.doc_id: [*kept.get(candidate.doc_id, []), unit]}
            size = len(PASTE_SEPARATOR.join(document_text(sources[doc_id], units)
                                            for doc_id, units in trial.items()))
            if size <= ceiling:
                kept = trial
                continue
            full = True
        candidate.decisions[unit.unit_id] = SkipReason.NO_ROOM
    order = {doc_id: position for position, doc_id in enumerate(kept)}
    for candidate in candidates:
        units = kept.get(candidate.doc_id)
        if units:
            source = sources[candidate.doc_id]
            candidate.text = document_text(source, units)
            candidate.card = source.card_state if isinstance(source, NoteSource) else None
            candidate.skipped = None
            candidate.paste_order = order[candidate.doc_id]
        elif candidate.units:
            best = candidate.best_unit
            assert best is not None
            candidate.skipped = candidate.decisions.get(best.unit_id) or SkipReason.NO_ROOM


def hook_output(event: HookEvent, context: str) -> str:
    return json.dumps({"hookSpecificOutput": {"hookEventName": event.value,
                                              "additionalContext": context}})


class MeaningState(StrEnum):
    OK = "ok"
    DOWN = "down"
    NO_PROMPT = "no prompt"


@dataclass(frozen=True)
class MeaningOutcome:
    """Whether the meaning search ran for a cue: its result, or why there is none."""

    state: MeaningState
    result: MeaningResult | None = None
    error: str | None = None

    def similarities(self) -> dict[str, float]:
        return self.result.similarity() if self.result else {}

    def log_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {"status": self.state.value}
        if self.result is not None:
            record["ms"] = self.result.ms
            if self.result.cached:
                record["cached"] = True
        if self.error:
            record["error"] = self.error
        return record


def prompt_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def meaning_outcome(prompt: str, cache: dict[str, Any] | None = None,
                    timeout: float = meaning_search.HOOK_TIMEOUT_SECONDS) -> MeaningOutcome:
    """The meaning search for the typed prompt. A cache holding this prompt's earlier
    result answers without asking the service; a successful search is stored in it."""
    if not prompt.strip():
        return MeaningOutcome(MeaningState.NO_PROMPT)
    key = prompt_key(prompt)
    if cache is not None and cache.get("prompt") == key:
        return MeaningOutcome(MeaningState.OK, MeaningResult.from_json(
            cache["hits"], ms=0.0, cached=True))
    try:
        result = meaning_search.search(prompt, timeout=timeout)
    except MeaningDown as error:
        return MeaningOutcome(MeaningState.DOWN, error=str(error))
    if cache is not None:
        cache.clear()
        cache.update({"prompt": key, "hits": result.to_json()})
    return MeaningOutcome(MeaningState.OK, result)


@dataclass(frozen=True)
class Recall:
    """The candidate documents for one cue, best first, what was pasted of each, and
    whether the meaning search ran."""

    terms: int
    candidates: list[RecallCandidate]
    meaning: MeaningOutcome = MeaningOutcome(MeaningState.NO_PROMPT)
    weights: RelevanceWeights | None = None

    @property
    def hits(self) -> list[LexicalHit]:
        return [candidate.hit for candidate in self.candidates]

    @property
    def pasted(self) -> list[RecallCandidate]:
        """Documents with something pasted, in paste order."""
        return sorted((c for c in self.candidates if c.text is not None),
                      key=lambda c: c.paste_order if c.paste_order is not None else 0)

    def additional_context(self) -> str | None:
        texts = [candidate.text for candidate in self.pasted if candidate.text is not None]
        return PASTE_SEPARATOR.join(texts) if texts else None


def recall(index: LexicalIndex, cue: Cue, shown: Collection[str], session_id: str,
           inject: bool, meaning: MeaningOutcome | None = None,
           hidden: Collection[str] = (), weights: RelevanceWeights | None = None,
           usefulness_path: Path | None = None, own_folder: str | None = None,
           vectors_path: Path | None = None, restated_path: Path | None = None) -> Recall:
    """Search the index with the cue, score every unit of every candidate document with
    its probability of helping, and paste the units that clear the paste rule
    (choose_units), are not items restating a memory note (drop_restated_items, which
    pastes the note instead), and are not near copies of each other or of a unit in context
    (drop_near_copy_items, keeping the newest session's item; drop_near_copies, preferring
    notes in own_folder), best first and whole, under the paste ceiling. A summary pastes its
    header and only the items that cleared. With inject unset nothing is pasted. Without a
    meaning result the keyword-and-name model scores the units. Documents in hidden are left
    out of every search."""
    meaning = meaning or MeaningOutcome(MeaningState.NO_PROMPT)
    weights = weights or load_weights()
    with_meaning = meaning.result is not None
    searched = candidate_documents(index, cue, meaning.result, hidden)
    sources: dict[str, DocumentSource] = {}
    gone: list[DocumentMatch] = []
    for match in searched.documents:
        source = document_source(index, match.doc_id)
        if isinstance(source, SkipReason):
            gone.append(match)
        else:
            sources[match.doc_id] = source
    records = usefulness_of(usefulness_path or usefulness_store.USEFULNESS_PATH,
                            [unit_id for source in sources.values()
                             for unit_id in unit_ids_of(source)])
    candidates = [RecallCandidate(match=match, units=document_units(
                      match, sources[match.doc_id], searched, weights, with_meaning, records),
                      bar=weights.bar_for(with_meaning))
                  for match in searched.documents if match.doc_id in sources]
    scope = CueScope(own_folder=own_folder, prompt_words=searched.prompt_terms,
                     work_items=work_items(cue_text(cue)))
    units = [unit for c in candidates for unit in c.units]
    decisions = choose_units(units, shown, session_id, weights, inject, with_meaning, scope)
    drop_restated_items(units, decisions,
                        restated_notes(restated_path or RESTATED_PATH,
                                       [unit.unit_id for unit in units]), PROJECTS_ROOT)
    drop_near_copy_items(units, decisions, shown,
                         {doc_id: source.day for doc_id, source in sources.items()
                          if isinstance(source, SummarySource)},
                         vectors_path or VECTORS_PATH)
    for candidate in candidates:
        candidate.decisions = {unit.unit_id: decisions[unit.unit_id] for unit in candidate.units}
    drop_near_copies(candidates, shown, own_folder, vectors_path or VECTORS_PATH)
    fill_paste(candidates, sources, weights.ceiling_chars)
    candidates += [RecallCandidate(match=match, units=[], skipped=SkipReason.NOTE_GONE,
                                   bar=weights.bar_for(with_meaning)) for match in gone]
    candidates.sort(key=lambda c: (-c.probability, c.doc_id))
    return Recall(terms=searched.cue_terms, candidates=candidates, meaning=meaning,
                  weights=weights)


def rebuilt_pastes(index: LexicalIndex,
                   documents: Sequence[tuple[str, Sequence[str] | None]]
                   ) -> list[Paste | SkipReason]:
    """What recall pastes now for documents pasted together after one logged cue, given as
    (document id, the unit ids pasted of it, or None when they were not logged), in paste
    order. A summary rebuilds from the logged items that still exist; a summary whose items
    were not logged cannot be rebuilt."""
    results: list[Paste | SkipReason] = []
    for doc_id, unit_ids in documents:
        source = document_source(index, doc_id)
        if isinstance(source, SkipReason):
            results.append(source)
            continue
        records = usefulness_of(usefulness_store.USEFULNESS_PATH, unit_ids_of(source))
        if isinstance(source, NoteSource):
            dispute = records.get(doc_id, NEUTRAL).dispute
            results.append(Paste(text=note_text(source, dispute), card=source.card_state))
            continue
        if unit_ids is None:
            results.append(SkipReason.ITEMS_NOT_LOGGED)
            continue
        by_unit = {item_unit_id(source.session_id, item.line): item for item in source.items}
        texts = [item_text(by_unit[u], records.get(u, NEUTRAL).dispute)
                 for u in unit_ids if u in by_unit]
        results.append(Paste(text=summary_text(source, texts), card=None) if texts
                       else SkipReason.NOTE_GONE)
    return results


def session_cue(state: SessionState, context: str) -> Cue:
    """The Q2 cue for a context: the session's last prompt and that context's tool events."""
    return Cue(prompt=state.prompt, tool_events=list(state.contexts.get(context, [])))


def signals_record(unit: UnitCandidate) -> dict[str, Any]:
    """A unit's probability and the inputs it was computed from, for the shadow log."""
    signals = asdict(unit.signals)
    signals["kind"] = unit.kind.value
    for name in ("keyword_strength", "cue_keyword_strength", "age_days", "usefulness"):
        signals[name] = round(signals[name], 3)
    return {"probability": round(unit.probability, 4), "inputs": signals}


def hit_record(candidate: RecallCandidate, terms: int, new: bool) -> dict[str, Any]:
    hit = candidate.hit
    record: dict[str, Any] = {
        "note_id": hit.note_id,
        "folder": hit.note_id.rsplit("/", 1)[0],
        "score": round(hit.score, 4),
        "entity_hits": list(hit.entity_hits),
        "strong_tier": hit.strong_tier,
        "bm25_per_term": round(hit.bm25 / terms, 2) if terms else 0.0,
        "passes_gate": candidate.passes_gate,
        "new_this_session": new,
    }
    if candidate.similarity is not None:
        record["similarity"] = candidate.similarity
    best = candidate.best_unit
    if best is not None:
        record.update(signals_record(best))
    if candidate.text is not None:
        record["pasted_chars"] = len(candidate.text)
        record["units"] = [unit.unit_id for unit in candidate.pasted_units]
    if candidate.card is not None:
        record["card"] = candidate.card.value
    if candidate.skipped is not None:
        record["skipped"] = candidate.skipped.value
    items = [unit for unit in candidate.units if unit.item is not None]
    if items:
        ranked = sorted(items, key=lambda unit: -unit.probability)
        shown = ranked[:LOGGED_ITEMS] + [u for u in ranked[LOGGED_ITEMS:]
                                         if candidate.decisions.get(u.unit_id) is None]
        record["items"] = [{"unit": unit.unit_id, "kind": unit.kind.value,
                            "probability": round(unit.probability, 4),
                            "similarity": unit.signals.unit_similarity,
                            "pasted": candidate.decisions.get(unit.unit_id) is None}
                           for unit in shown]
    return record


def log_recall(state: SessionState, payload: dict[str, Any], event: HookEvent,
               context: str, index_path: Path, inject: bool) -> str | None:
    """Search the shadow index with the Q2 cue and log the best candidates and every pasted
    one, if any, and every search the meaning service did not answer, with or without hits.
    With inject, returns the additionalContext text for the units to paste, or None."""
    cue = session_cue(state, context)
    if not cue.prompt and not cue.tool_events:
        return None
    meaning = meaning_outcome(cue.prompt, state.meaning_cache)
    index = LexicalIndex.open_read_only(index_path)
    try:
        in_context = state.in_context()
        found = recall(index, cue, set(state.read) | set(state.injected), state.session_id,
                       inject, meaning, own_folder=session_memory_folder(payload, state.cwd))
    finally:
        index.db.close()
    pasted = found.pasted
    injections = [candidate.doc_id for candidate in pasted]
    for candidate in pasted:
        if session_id_of_document(candidate.doc_id) is None:
            state.injected.append(candidate.doc_id)
        else:
            state.injected.extend(unit.unit_id for unit in candidate.pasted_units)
    if not found.candidates and meaning.state is not MeaningState.DOWN:
        return None
    logged = pasted + [c for c in found.candidates[:LOGGED_DOCUMENTS] if c.text is None]
    logged.sort(key=lambda c: (-c.probability, c.doc_id))
    hit_records = []
    for candidate in logged:
        new = candidate.doc_id not in in_context
        if new:
            state.logged.append(candidate.doc_id)
        hit_records.append(hit_record(candidate, found.terms, new))
    cue_text_logged = "\n".join(p for p in (cue.prompt, *cue.tool_events) if p)
    record: dict[str, Any] = {
        "id": secrets.token_hex(4),
        "ts": local_now(),
        "session_id": state.session_id,
        "cwd": payload.get("cwd", state.cwd),
        "event": event.value,
    }
    if context != MAIN_CONTEXT:
        record["agent_id"] = context
    if event is HookEvent.POST_TOOL_USE:
        record["tool_name"] = payload.get("tool_name")
    record["cue"] = cue_text_logged[:CUE_LOG_CHARS]
    record["query_terms"] = found.terms
    record["meaning"] = meaning.log_record()
    record["hits"] = hit_records
    if inject:
        record["injected"] = injections
        context_text = found.additional_context()
        if context_text:
            record["pasted_chars"] = len(context_text)
    record["latency_ms"] = round((time.perf_counter() - _STARTED) * 1000, 1)
    state.logged_events += 1
    append_jsonl(SHADOW_LOG, record)
    return found.additional_context()


# ------------------------------------------------------------------------- handlers


def handle_session_start(payload: dict[str, Any], session_id: str, cwd: str) -> None:
    with locked_state(session_id, cwd) as state:
        state.cwd = cwd
        if payload.get("source") in CONTEXT_RESET_SOURCES:
            state.reset_context()


def handle_user_prompt(payload: dict[str, Any], session_id: str, cwd: str,
                       index_path: Path, inject: bool) -> str | None:
    """A prompt with no human text is counted and otherwise ignored: no log entry, and
    the session keeps its previous prompt."""
    human = human_text(required_str(payload, "prompt"))
    with locked_state(session_id, cwd) as state:
        if not human:
            state.count(HARNESS_PROMPT_COUNT)
            return None
        state.count(HookEvent.USER_PROMPT_SUBMIT.value)
        state.prompt = redact_text(human).text
        return log_recall(state, payload, HookEvent.USER_PROMPT_SUBMIT, MAIN_CONTEXT,
                          index_path, inject)


def handle_post_tool_use(payload: dict[str, Any], session_id: str, cwd: str,
                         index_path: Path, inject: bool) -> str | None:
    """A subagent's tool call is counted and not searched: those searches almost never
    paste."""
    tool_name = required_str(payload, "tool_name")
    tool_input = payload.get("tool_input")
    if payload.get("agent_id"):
        with locked_state(session_id, cwd) as state:
            state.count(SUBAGENT_TOOL_COUNT)
        return None
    with locked_state(session_id, cwd) as state:
        state.count(HookEvent.POST_TOOL_USE.value)
        state.add_tool_event(MAIN_CONTEXT, tool_event_line(tool_name, tool_input))
        if isinstance(tool_input, dict):
            state.mark_read(notes_read_by_tool(tool_name, tool_input))
        return log_recall(state, payload, HookEvent.POST_TOOL_USE, MAIN_CONTEXT, index_path,
                          inject)


def claude_files(cwd: str) -> list[Path]:
    """The CLAUDE.md files in effect for a session in cwd: the user's own, then each from
    the home directory down to cwd."""
    files = [Path.home() / ".claude" / "CLAUDE.md"]
    here = Path(cwd) if cwd else None
    if here is not None and here.is_relative_to(Path.home()):
        parts = here.relative_to(Path.home()).parts
        files += [Path.home().joinpath(*parts[:depth]) / "CLAUDE.md"
                  for depth in range(len(parts) + 1)]
    return files


def handle_pre_tool_use(payload: dict[str, Any], session_id: str, cwd: str) -> str | None:
    """A reminder of the user's words and rules before an action that is hard to take back
    (ccmem.reminders); None for every other tool call."""
    from ccmem.reminders import reminder_for

    reminder = reminder_for(
        required_str(payload, "tool_name"), payload.get("tool_input"),
        Path(str(payload.get("transcript_path") or "")), claude_files(cwd),
        [session_memory_folder(payload, cwd), memory_folder_of(str(Path.home()))])
    if reminder is None:
        return None
    log_activity(Activity.REMINDER_SHOWN, session_id=session_id, action=reminder.action.name,
                 asked=reminder.asked_in_latest, agent_id=payload.get("agent_id"))
    return reminder.text


def index_is_stale(index_path: Path) -> bool:
    """True when the index is missing, or a memory note, memory folder or stored episode
    changed after it was built. Folder mtimes catch deleted and renamed notes."""
    if not index_path.is_file():
        return True
    built = index_path.stat().st_mtime_ns
    if EPISODES_DIR.is_dir() and (EPISODES_DIR.stat().st_mtime_ns > built or any(
            path.stat().st_mtime_ns > built for path in EPISODES_DIR.glob("*.json"))):
        return True
    for folder in PROJECTS_ROOT.glob("*/memory"):
        if folder.stat().st_mtime_ns > built:
            return True
        for note in folder.glob("*.md"):
            if note.name != MEMORY_INDEX_FILENAME and note.stat().st_mtime_ns > built:
                return True
    return False


class IndexScope(StrEnum):
    """Which indexes a background refresh rebuilds, as the `mem index` flag."""

    NOTES = "--notes"
    ALL = "--all"


def start_index_refresh(scope: IndexScope, reason: str) -> None:
    """Ask the index job (ccmem.jobs) to rebuild the indexes, then write cards for memory
    notes that are new or changed and check them for repeats and contradictions. The build
    writes a temp file and renames it, so readers never see a partial index."""
    log_activity(Activity.INDEX_REFRESH_STARTED, scope=scope.name.lower(), reason=reason)
    jobs.request(jobs.Job.INDEX, {"scope": scope.value, "reason": reason})


def refresh_index_if_stale(index_path: Path, reason: str) -> bool:
    """Start a notes index refresh when the index is stale; True when one started."""
    if not index_is_stale(index_path):
        return False
    start_index_refresh(IndexScope.NOTES, reason)
    return True


def wrote_memory_note(tool_name: str, tool_input: Any) -> bool:
    if tool_name not in ("Write", "Edit") or not isinstance(tool_input, dict):
        return False
    return memory_note_id(str(tool_input.get("file_path", ""))) is not None


SESSION_END_POLL_SECONDS = 2.0
# Claude Code stops a SessionEnd hook after a short budget, so the rewrite runs in the
# session-end job, which starts once the session has stopped writing its transcript.
SESSION_END_QUIET_SECONDS = float(os.environ.get("CCM_SESSION_END_QUIET_SECONDS", "30"))
SESSION_END_MAX_WAIT_SECONDS = 15 * 60
SCRUB_ATTEMPTS = 3
"""Tries at a file that keeps changing while it is redacted, each after it goes quiet."""


def start_session_end_job(session_id: str, payload: dict[str, Any]) -> None:
    """Hand the redaction to the session-end job (ccmem.jobs), and return at once. The
    job waits for the Claude Code process running this hook to exit."""
    jobs.request(jobs.Job.SESSION_END, {"owner_pid": os.getppid(), "payload": payload},
                 session_id)


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_for_quiet_transcript(owner_pid: int | None, transcript: Path) -> None:
    """Return when the owning Claude Code process has exited, or the transcript has not
    changed for SESSION_END_QUIET_SECONDS, or SESSION_END_MAX_WAIT_SECONDS has passed.
    With no owner_pid, only the transcript's quiet counts."""
    started = time.monotonic()
    last_change = started
    last_stat = transcript.stat() if transcript.is_file() else None
    while time.monotonic() - started < SESSION_END_MAX_WAIT_SECONDS:
        if owner_pid is not None and not _process_alive(owner_pid):
            return
        current = transcript.stat() if transcript.is_file() else None
        if current is None or last_stat is None or (current.st_size, current.st_mtime_ns) != (
            last_stat.st_size, last_stat.st_mtime_ns
        ):
            last_change = time.monotonic()
            last_stat = current
        if time.monotonic() - last_change >= SESSION_END_QUIET_SECONDS:
            return
        time.sleep(SESSION_END_POLL_SECONDS)


def handle_session_end(payload: dict[str, Any], session_id: str, owner_pid: int) -> int:
    """Redact this session's transcript and its subagent transcripts, unless a live process
    other than owner_pid (the ending one) now holds the session, as after a resume. That
    check runs again before each file. Returns 1 when any file failed, after logging every
    outcome."""
    # The rewriter loads only here, keeping it off the per-event path.
    from ccmem import redact_files
    from ccmem.redact_files import FileApply, FileChangedWhileRedacting, TargetFile

    record: dict[str, Any] = {
        "ts": local_now(),
        "session_id": session_id,
        "reason": payload.get("reason"),
    }
    transcript_path = payload.get("transcript_path") or ""
    transcript = Path(transcript_path)
    if not transcript_path or not transcript.is_file():
        record["status"] = "no transcript"
        append_jsonl(REDACTION_LOG, record)
        return 0
    if transcript.stem != session_id:
        raise HookInputError("transcript_path does not name this session")
    claude_home = redact_files.DEFAULT_CLAUDE_HOME
    targets = redact_files.session_targets(claude_home, transcript)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = redact_files.DEFAULT_BACKUP_ROOT / f"{stamp}-session-end-{session_id}"
    backup_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    started = time.perf_counter()

    def resumed_elsewhere() -> bool:
        running = redact_files.running_session_pids(claude_home)
        return bool(running.get(session_id, set()) - {owner_pid})

    def scrub(target: TargetFile) -> FileApply:
        attempt = 1
        while True:
            if resumed_elsewhere():
                return FileApply(target.relative, "skipped: resumed in another process")
            try:
                return redact_files.apply_file(target, backup_dir)
            except FileChangedWhileRedacting as error:
                if attempt == SCRUB_ATTEMPTS:
                    return FileApply(target.relative,
                                     f"failed: {error}, {SCRUB_ATTEMPTS} times")
                attempt += 1
                wait_for_quiet_transcript(None, target.path)
            except (redact_files.ApplyError, OSError, UnicodeDecodeError) as error:
                return FileApply(target.relative, f"failed: {error}")

    results = [scrub(target) for target in targets]
    if not any(backup_dir.iterdir()):
        backup_dir.rmdir()
    else:
        record["backup_dir"] = str(backup_dir)
    record["seconds"] = round(time.perf_counter() - started, 2)
    record["files"] = [asdict(result) for result in results]
    failed = any(result.status.startswith("failed") for result in results)
    skipped = any(result.status.startswith("skipped") for result in results)
    record["status"] = "failed" if failed else "skipped" if skipped else "done"
    append_jsonl(REDACTION_LOG, record)
    return 1 if failed else 0


def run(payload: dict[str, Any], index_path: Path, inject: bool) -> int:
    """Handle one hook event, printing the injection, if any, when inject is set."""
    event = HookEvent(required_str(payload, "hook_event_name"))
    session_id = required_str(payload, "session_id")
    check_session_id(session_id)
    cwd = payload.get("cwd") or ""
    context: str | None = None
    match event:
        case HookEvent.SESSION_START:
            handle_session_start(payload, session_id, cwd)
            source = payload.get("source")
            refreshed = refresh_index_if_stale(index_path, "session start: index stale")
            extracting = source == "compact" and start_episode_extraction(
                session_id, payload.get("transcript_path") or "")
            log_activity(Activity.SESSION_START, session_id=session_id, source=source, cwd=cwd,
                         inject=inject, index_refresh=refreshed, extraction=extracting)
        case HookEvent.USER_PROMPT_SUBMIT:
            refresh_index_if_stale(index_path, "prompt: index stale")
            context = handle_user_prompt(payload, session_id, cwd, index_path, inject)
        case HookEvent.POST_TOOL_USE:
            context = handle_post_tool_use(payload, session_id, cwd, index_path, inject)
            tool_name = required_str(payload, "tool_name")
            if wrote_memory_note(tool_name, payload.get("tool_input")):
                note = memory_note_id(str(payload["tool_input"]["file_path"]))
                log_activity(Activity.NOTE_WRITTEN, session_id=session_id, note=note,
                             tool=tool_name)
                start_index_refresh(IndexScope.NOTES, f"memory note written: {note}")
        case HookEvent.PRE_TOOL_USE:
            context = handle_pre_tool_use(payload, session_id, cwd)
        case HookEvent.SESSION_END:
            log_activity(Activity.SESSION_END, session_id=session_id,
                         reason=payload.get("reason"), cwd=cwd)
            start_session_end_job(session_id, payload)
    if context:
        sys.stdout.write(hook_output(event, context))
    return 0


def start_episode_extraction(session_id: str, transcript_path: str) -> bool:
    """Ask the summarise job (ccmem.jobs) to extract the session's episodes, judge its
    pastes and rebuild the indexes. False, logged, when the session ran without a
    transcript: it is neither summarised nor judged."""
    if not transcript_path or not Path(transcript_path).is_file():
        log_activity(Activity.NO_TRANSCRIPT, session_id=session_id)
        return False
    jobs.request(jobs.Job.SUMMARISE, {"transcript": transcript_path}, session_id)
    return True


def run_session_end_worker(owner_pid: int, payload: dict[str, Any]) -> int:
    """Scrub the ended session's transcript once it goes quiet, then ask for its summary."""
    session_id = required_str(payload, "session_id")
    check_session_id(session_id)
    wait_for_quiet_transcript(owner_pid, Path(payload.get("transcript_path") or ""))
    status = handle_session_end(payload, session_id, owner_pid)
    start_episode_extraction(session_id, payload.get("transcript_path") or "")
    return status


def main() -> int:
    payload = json.load(sys.stdin)
    if not isinstance(payload, dict):
        raise HookInputError("hook input is not a JSON object")
    return run(payload, SHADOW_INDEX_PATH, inject=os.environ.get(INJECT_ENV) != "0")


if __name__ == "__main__":
    sys.exit(main())
