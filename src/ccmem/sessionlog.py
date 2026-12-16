"""Which sessions have the recall hook, what it pasted into each one and after what, and a
live feed of searches, pastes and lifecycle steps (`mem sessions`, `mem session`, `mem tail`).

Read from the recall log (shadow.jsonl), the activity log, the hook's per-session state
files and Claude Code's running-session records. Pasted text is not logged; the drill-down
rebuilds it from the notes index and the logged cue with the hook's own recall_text.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

from ccmem.activity import LOCAL_ZONE, Activity, read_jsonl
from ccmem.episodes_store import session_id_of_document
from ccmem.status import (
    RECALL_EVENTS,
    SessionNames,
    StatusLocations,
    activity_line,
    hook_state,
    meaning_was_down,
    parse_moment,
    running_sessions,
    scrub_line,
    similarity_words,
)

TRIGGER_CHARS = 90
CUE_LOG_CHARS = 600
"""The hook keeps this many characters of each cue; a longer cue was cut short."""
CONTEXT_RESET_SOURCES = frozenset({"clear", "compact"})
TAIL_POLL_SECONDS = 0.5
_TOOL_LINE = re.compile(r"^(?:mcp__[\w-]+|[A-Z][A-Za-z]+): ")
MEANING_DOWN_MARK = "[meaning search down: keywords and names only]"


class MissReason(StrEnum):
    """Why a search that found something pasted nothing, as told by the logs."""

    TOO_WEAK = "match too weak"
    ALREADY_SHOWN = "already shown"
    ALREADY_READ = "already read in this session"
    OWN_SESSION = "from this session"
    PASTING_OFF = "pasting was off"
    NO_DETAILS = "logged before match details were kept"


class SessionLookupError(LookupError):
    """No session, or more than one, matches what was typed."""


# --------------------------------------------------------------------------- times


def when(ts: str, now: datetime | None = None) -> str:
    """Like "8:50 pm" today and "28 Nov 8:50 pm" on another day, in New Zealand time."""
    local = parse_moment(ts).astimezone(LOCAL_ZONE)
    today = (now or datetime.now(LOCAL_ZONE)).astimezone(LOCAL_ZONE).date()
    hour = local.hour % 12 or 12
    clock = f"{hour}:{local.minute:02d} {'am' if local.hour < 12 else 'pm'}"
    return clock if local.date() == today else f"{local.day} {local:%b} {clock}"


def iso_of_epoch(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, LOCAL_ZONE).isoformat(timespec="seconds")


def short_folder(cwd: str | None) -> str:
    if not cwd:
        return "-"
    home = str(Path.home())
    return "~" + cwd[len(home):] if cwd == home or cwd.startswith(home + "/") else cwd


def shorten(text: str, chars: int = TRIGGER_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= chars else flat[:chars - 3].rstrip() + "..."


# --------------------------------------------------------------------------- records


@dataclass
class LogSources:
    """Everything read once per command: both logs, running sessions and names."""

    locations: StatusLocations
    recalls: list[dict[str, Any]]
    activity: list[dict[str, Any]]
    running: dict[str, dict[str, Any]]
    names: SessionNames

    @classmethod
    def read(cls, locations: StatusLocations) -> LogSources:
        running = {r["sessionId"]: r for r in running_sessions(locations.claude_home)}
        return cls(
            locations=locations,
            recalls=read_jsonl(locations.recall_log),
            activity=read_jsonl(locations.activity_log),
            running=running,
            names=SessionNames(running={sid: r["name"] for sid, r in running.items()
                                        if r.get("name")},
                               episodes_dir=locations.episodes_dir))

    tool_calls: ToolCallFinder = field(init=False)
    _titles: dict[str, str] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.tool_calls = ToolCallFinder(self.locations.projects_root)

    def name_of(self, session_id: str) -> str | None:
        """The running session's name, else its summary title, else its title in the
        session list."""
        running = self.running.get(session_id, {}).get("name")
        return (running or self.names._stored_title(session_id)
                or self._listed_titles().get(session_id))

    def _listed_titles(self) -> dict[str, str]:
        if self._titles is None:
            self._titles = {}
            path = self.locations.sessions_index
            if path.is_file():
                db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    self._titles = {sid: title for sid, title in db.execute(
                        "SELECT session_id, coalesce(title, ai_title) FROM session") if title}
                except sqlite3.Error:
                    pass
                finally:
                    db.close()
        return self._titles

    def trigger(self, record: dict[str, Any]) -> str:
        return trigger(record, self.tool_calls)

    def label(self, session_id: str) -> str:
        return self.names.label(session_id)


@dataclass
class ToolCall:
    moment: float
    name: str
    tool_input: dict[str, Any]


@dataclass
class ToolCallFinder:
    """The tool calls in a session's transcripts, read once and then only what was
    appended, to name the call behind a search whose logged cue was cut short."""

    projects_root: Path
    _calls: dict[Path, list[ToolCall]] = field(default_factory=dict)
    _offsets: dict[Path, int] = field(default_factory=dict)

    def transcript(self, session_id: str, agent_id: str | None) -> Path | None:
        pattern = (f"*/{session_id}/subagents/agent-{agent_id}.jsonl" if agent_id
                   else f"*/{session_id}.jsonl")
        return next(iter(self.projects_root.glob(pattern)), None)

    def calls(self, path: Path) -> list[ToolCall]:
        calls = self._calls.setdefault(path, [])
        offset = self._offsets.get(path, 0)
        try:
            size = path.stat().st_size
            if size < offset:
                calls.clear()
                offset = 0
            with path.open("rb") as handle:
                handle.seek(offset)
                chunk = handle.read(size - offset)
        except OSError:
            return calls
        complete = chunk.rfind(b"\n") + 1
        self._offsets[path] = offset + complete
        for line in chunk[:complete].splitlines():
            if b'"tool_use"' not in line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            content = (entry.get("message") or {}).get("content")
            if entry.get("type") != "assistant" or not isinstance(content, list):
                continue
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_use":
                    calls.append(ToolCall(moment=parse_moment(entry["timestamp"]).timestamp(),
                                          name=item.get("name", ""),
                                          tool_input=item.get("input") or {}))
        return calls

    def latest(self, record: dict[str, Any]) -> str | None:
        """The cue line of the last call to the record's tool before the record, if the
        transcript is still there."""
        from ccmem.hook import tool_event_line

        path = self.transcript(record["session_id"], record.get("agent_id"))
        if path is None:
            return None
        before = parse_moment(record["ts"]).timestamp() + 1
        for call in reversed(self.calls(path)):
            if call.moment <= before and call.name == record.get("tool_name"):
                return tool_event_line(call.name, call.tool_input)
        return None


def trigger(record: dict[str, Any], tool_calls: ToolCallFinder | None = None) -> str:
    """What started a logged search: the typed prompt, or the tool call."""
    cue: str = record.get("cue", "")
    lines = cue.split("\n")
    cut_short = len(cue) >= CUE_LOG_CHARS
    who = "subagent " if record.get("agent_id") else ""
    if record.get("event") == "UserPromptSubmit":
        while len(lines) > 1 and _TOOL_LINE.match(lines[-1]):
            lines.pop()
        return f'prompt "{shorten(" ".join(lines))}"'
    tool_name = record.get("tool_name") or "tool"
    last = lines[-1] if lines else ""
    if not cut_short and last.startswith(f"{tool_name}: "):
        return f"{who}{shorten(last)}"
    found = tool_calls.latest(record) if tool_calls else None
    return f"{who}{shorten(found)}" if found else f"{who}{tool_name} call"


def day(ts: str) -> str:
    """Like "27 Nov" in New Zealand time."""
    local = parse_moment(ts).astimezone(LOCAL_ZONE)
    return f"{local.day} {local:%b}"


def document_title(locations: StatusLocations, document_id: str) -> str:
    """Like `note project_x.md, written 28 Nov` or `past session "Title", 27 Nov`."""
    row = _index_row(locations.notes_index, document_id)
    if session_id_of_document(document_id) is not None:
        title = f'past session "{row[0]}"' if row else f"past session {document_id}"
        return f"{title}, {day(row[1])}" if row and row[1] else title
    path = locations.projects_root / document_id
    if not path.is_file():
        return f"note {Path(document_id).name} (file gone)"
    return f"note {Path(document_id).name}, written {day(iso_of_epoch(path.stat().st_mtime))}"


def _index_row(notes_index: Path, document_id: str) -> tuple[str, str] | None:
    if not notes_index.is_file():
        return None
    db = sqlite3.connect(f"file:{notes_index}?mode=ro", uri=True)
    try:
        return db.execute("SELECT name, as_of FROM note WHERE id = ?",
                          (document_id,)).fetchone()
    finally:
        db.close()


@dataclass
class SessionReasoner:
    """Works out why each search in one session pasted nothing, by replaying the
    session's pastes and context resets in time order."""

    session_id: str
    pasted: set[str] = field(default_factory=set)

    def reset(self) -> None:
        self.pasted.clear()

    def miss(self, record: dict[str, Any]) -> tuple[str, MissReason]:
        """The best hit worth explaining and why it was not pasted."""
        hits = record["hits"]
        if "passes_gate" not in hits[0]:
            return hits[0]["note_id"], MissReason.NO_DETAILS
        strong = [h["note_id"] for h in hits if h["passes_gate"]]
        if not strong:
            return hits[0]["note_id"], MissReason.TOO_WEAK
        if "injected" not in record:
            return strong[0], MissReason.PASTING_OFF
        for note_id in strong:
            if note_id in self.pasted:
                return note_id, MissReason.ALREADY_SHOWN
        for note_id in strong:
            if session_id_of_document(note_id) == self.session_id:
                return note_id, MissReason.OWN_SESSION
        return strong[0], MissReason.ALREADY_READ

    def paste(self, record: dict[str, Any]) -> None:
        self.pasted.update(record.get("injected") or [])


def session_timeline(sources: LogSources, session_id: str) -> Iterator[dict[str, Any]]:
    """The session's recall records and context resets, in time order."""
    records = [r for r in sources.recalls if r.get("session_id") == session_id]
    records += [r for r in sources.activity if r.get("session_id") == session_id]
    yield from sorted(records, key=lambda r: parse_moment(r["ts"]))


def is_context_reset(record: dict[str, Any]) -> bool:
    return (record.get("activity") == Activity.SESSION_START
            and record.get("source") in CONTEXT_RESET_SOURCES)


# --------------------------------------------------------------------------- session list


@dataclass
class SessionRow:
    session_id: str
    name: str | None
    folder: str
    running: bool
    connected: bool
    last_activity: str | None
    searches: int
    pastes: int


@dataclass
class SessionList:
    hours: int
    sessions: list[SessionRow]


def gather_sessions(sources: LogSources, hours: int) -> SessionList:
    """Running sessions, then sessions with the hook that were active in the last `hours`."""
    locations = sources.locations
    since = datetime.now(LOCAL_ZONE) - timedelta(hours=hours)
    pastes: dict[str, int] = {}
    last_seen: dict[str, str] = {}
    for record in sources.recalls:
        session_id = record["session_id"]
        pastes[session_id] = pastes.get(session_id, 0) + len(record.get("injected") or [])
        last_seen[session_id] = record["ts"]
    candidates = set(sources.running)
    if locations.hook_state_dir.is_dir():
        for path in locations.hook_state_dir.glob("*.json"):
            if datetime.fromtimestamp(path.stat().st_mtime, LOCAL_ZONE) >= since:
                candidates.add(path.stem)
    rows = []
    for session_id in candidates:
        state = hook_state(locations, session_id)
        running = sources.running.get(session_id)
        moments = [last_seen.get(session_id)]
        if state is not None:
            moments.append(iso_of_epoch(
                (locations.hook_state_dir / f"{session_id}.json").stat().st_mtime))
        if running and running.get("updatedAt"):
            moments.append(iso_of_epoch(running["updatedAt"] / 1000))
        known = [m for m in moments if m]
        events = (state or {}).get("events", {})
        rows.append(SessionRow(
            session_id=session_id, name=sources.name_of(session_id),
            folder=short_folder((running or {}).get("cwd") or (state or {}).get("cwd")),
            running=running is not None, connected=state is not None,
            last_activity=max(known, key=parse_moment) if known else None,
            searches=sum(events.get(event, 0) for event in RECALL_EVENTS),
            pastes=pastes.get(session_id, 0)))
    rows.sort(key=lambda r: (not r.running,
                             -parse_moment(r.last_activity).timestamp() if r.last_activity
                             else 0.0))
    return SessionList(hours=hours, sessions=rows)


# --------------------------------------------------------------------------- resolve


def known_session_ids(sources: LogSources) -> set[str]:
    ids = set(sources.running) | {r["session_id"] for r in sources.recalls}
    state_dir = sources.locations.hook_state_dir
    if state_dir.is_dir():
        ids |= {p.stem for p in state_dir.glob("*.json")}
    return ids


def resolve_session(sources: LogSources, query: str) -> str:
    """A session by full id, id prefix, exact name, or a unique part of its name."""
    ids = known_session_ids(sources)
    if query in ids:
        return query
    lowered = query.lower()
    for test in (lambda sid, name: sid.startswith(query),
                 lambda sid, name: name.lower() == lowered,
                 lambda sid, name: lowered in name.lower()):
        found = sorted(sid for sid in ids if test(sid, sources.name_of(sid) or ""))
        if len(found) == 1:
            return found[0]
        if found:
            listed = ", ".join(sources.label(sid) for sid in found[:10])
            raise SessionLookupError(f"{query!r} matches {len(found)} sessions: {listed}")
    raise SessionLookupError(f"no session matches {query!r} (mem sessions lists them)")


# --------------------------------------------------------------------------- drill-down


CARD_MARKS = {
    "none": " (no card yet: pasted its description)",
    "stale": " (card older than the note: pasted its description)",
}
"""What `mem session` adds to a pasted note's title, by the card status logged with the paste."""


@dataclass
class PastedDocument:
    document_id: str
    title: str
    text: str | None
    note: str | None
    """Why the text may differ from what was pasted, or why it is missing."""


@dataclass
class Entry:
    ts: str
    trigger: str
    pasted: list[PastedDocument]
    best: str | None = None
    reason: str | None = None
    repeats: int = 1
    last_ts: str | None = None
    meaning_down: bool = False


@dataclass
class SessionHistory:
    session: SessionRow
    entries: list[Entry]


def changed_since(locations: StatusLocations, document_id: str, ts: str) -> str | None:
    """When the note or summary file changed after ts, that time; else None."""
    summary_session = session_id_of_document(document_id)
    path = (locations.episodes_dir / f"{summary_session}.json" if summary_session
            else locations.projects_root / document_id)
    if not path.is_file():
        return None
    changed = path.stat().st_mtime
    logged_to_the_second = parse_moment(ts).timestamp() + 1
    return iso_of_epoch(changed) if changed >= logged_to_the_second else None


def rebuilt_texts(locations: StatusLocations, record: dict[str, Any]
                  ) -> list[tuple[str | None, str | None]]:
    """For each document a recall record pasted: the text the hook pastes for it now after
    the logged cue, and a note on how it may differ from what was pasted then."""
    from ccmem import hook
    from ccmem.lexical import LexicalIndex

    document_ids = list(record["injected"])
    logged_units = {hit["note_id"]: hit.get("units") for hit in record["hits"]}
    in_index = [d for d in document_ids if _index_row(locations.notes_index, d) is not None]
    rebuilt: dict[str, hook.Paste | hook.SkipReason] = {}
    if in_index:
        index = LexicalIndex.open_read_only(locations.notes_index)
        try:
            results = hook.rebuilt_pastes(index, [(d, logged_units.get(d)) for d in in_index])
        finally:
            index.db.close()
        rebuilt = dict(zip(in_index, results, strict=True))
    texts: list[tuple[str | None, str | None]] = []
    for document_id in document_ids:
        result = rebuilt.get(document_id)
        if result is None:
            texts.append((None, "no longer in the notes index, so the text cannot be rebuilt"))
        elif result is hook.SkipReason.NOTE_GONE:
            texts.append((None, "the note file is gone, so the text cannot be rebuilt"))
        elif isinstance(result, hook.SkipReason):
            texts.append((None, f"it would not be pasted now: {result.value}"))
        else:
            changed = changed_since(locations, document_id, record["ts"])
            texts.append((result.text, (
                f"changed at {when(changed)}, after this paste: this is the text as it "
                "would be pasted now, not exactly what was pasted then") if changed else None))
    return texts


def session_row(sources: LogSources, session_id: str) -> SessionRow:
    for row in gather_sessions(sources, hours=24 * 365 * 10).sessions:
        if row.session_id == session_id:
            return row
    state = hook_state(sources.locations, session_id)
    return SessionRow(session_id=session_id, name=sources.name_of(session_id),
                      folder=short_folder((state or {}).get("cwd")),
                      running=session_id in sources.running, connected=state is not None,
                      last_activity=None, searches=0,
                      pastes=sum(len(r.get("injected") or []) for r in sources.recalls
                                 if r["session_id"] == session_id))


def gather_history(sources: LogSources, session_id: str, full: bool, pasted_only: bool
                   ) -> SessionHistory:
    locations = sources.locations
    reasoner = SessionReasoner(session_id)
    entries: list[Entry] = []
    for record in session_timeline(sources, session_id):
        if "activity" in record:
            if is_context_reset(record):
                reasoner.reset()
            continue
        down = meaning_was_down(record)
        if not record.get("hits"):
            if down and not pasted_only:
                entries.append(Entry(ts=record["ts"], trigger=sources.trigger(record), pasted=[],
                                     best="nothing", reason="no keyword or name match",
                                     meaning_down=True))
            continue
        hits = {hit["note_id"]: hit for hit in record["hits"]}
        if record.get("injected"):
            texts = (rebuilt_texts(locations, record) if full
                     else [(None, None)] * len(record["injected"]))
            documents = []
            for document_id, (text, note) in zip(record["injected"], texts, strict=True):
                hit = hits.get(document_id, {})
                documents.append(PastedDocument(
                    document_id=document_id,
                    title=document_title(locations, document_id)
                    + CARD_MARKS.get(hit.get("card"), "") + similarity_words(hit),
                    text=text, note=note))
            entries.append(Entry(ts=record["ts"], trigger=sources.trigger(record),
                                 pasted=documents, meaning_down=down))
            reasoner.paste(record)
            continue
        if pasted_only:
            continue
        best, reason = reasoner.miss(record)
        title = document_title(locations, best) + similarity_words(hits.get(best, {}))
        previous = entries[-1] if entries else None
        if previous and not previous.pasted and (
                previous.best, previous.reason, previous.meaning_down) == (
                title, reason.value, down):
            previous.repeats += 1
            previous.last_ts = record["ts"]
            continue
        entries.append(Entry(ts=record["ts"], trigger=sources.trigger(record), pasted=[], best=title,
                             reason=reason.value, meaning_down=down))
    return SessionHistory(session=session_row(sources, session_id), entries=entries)


# --------------------------------------------------------------------------- tail


TAIL_LABEL_CHARS = 16
"""Width of the session column in `mem tail` over every session."""


def short_document_title(locations: StatusLocations, document_id: str) -> str:
    """Like `note project_x.md` or `past session "Title"`."""
    if session_id_of_document(document_id) is not None:
        row = _index_row(locations.notes_index, document_id)
        return f'past session "{row[0]}"' if row else f"past session {document_id}"
    return f"note {Path(document_id).name}"


def live_line(record: dict[str, Any], sources: LogSources,
              reasoners: dict[str, SessionReasoner], label: bool) -> str | None:
    """One printed line for a new log record, or None when it says nothing new. A search
    line leads with its outcome and ends with what started it, so a cut line keeps the
    outcome."""
    session_id = record.get("session_id")
    who = (f"{sources.names.short_label(session_id, TAIL_LABEL_CHARS):<{TAIL_LABEL_CHARS}}  "
           if label and session_id else "")
    stamp = when(record["ts"])
    if record.get("source") == SCRUB_SOURCE:
        return f"{stamp:>16}  {scrub_line(record, sources.names)}"
    if "activity" in record:
        if session_id and is_context_reset(record):
            reasoners.setdefault(session_id, SessionReasoner(session_id)).reset()
        return f"{stamp:>16}  {activity_line(record, sources.names)}"
    if not session_id:
        return None
    down = f"  {MEANING_DOWN_MARK}" if meaning_was_down(record) else ""
    after = f"after {sources.trigger(record)}"
    if not record.get("hits"):
        return f"{stamp:>16}  {who}nothing found  {after}{down}" if down else None
    reasoner = reasoners.setdefault(session_id, SessionReasoner(session_id))
    hits = {hit["note_id"]: hit for hit in record["hits"]}
    if record.get("injected"):
        reasoner.paste(record)
        titles = ", ".join(document_title(sources.locations, d)
                           + similarity_words(hits.get(d, {})) for d in record["injected"])
        return f"{stamp:>16}  {who}PASTED {titles}  {after}{down}"
    best, reason = reasoner.miss(record)
    return (f"{stamp:>16}  {who}no paste ({reason.value}): best "
            f"{short_document_title(sources.locations, best)}"
            f"{similarity_words(hits.get(best, {}))}  {after}{down}")


SCRUB_SOURCE = "scrub"


@dataclass
class Follower:
    """Reads lines appended to a file since the last call; starts at the current end."""

    path: Path
    source: str | None = None
    offset: int = 0

    def __post_init__(self) -> None:
        self.offset = self.path.stat().st_size if self.path.is_file() else 0

    def new_records(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        size = self.path.stat().st_size
        if size < self.offset:
            self.offset = 0
        if size == self.offset:
            return []
        with self.path.open("rb") as handle:
            handle.seek(self.offset)
            chunk = handle.read(size - self.offset)
        complete = chunk.rfind(b"\n") + 1
        self.offset += complete
        records = [json.loads(line) for line in chunk[:complete].decode("utf-8").splitlines()
                   if line.strip()]
        if self.source:
            for record in records:
                record["source"] = self.source
        return records


def tail(locations: StatusLocations, session_id: str | None, emit: Callable[[str], None],
         rounds: int | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
    """Print each new search, paste, note write, background job and transcript scrub until
    interrupted, or for `rounds` polls. With a session id, only that session's records and
    the background jobs that belong to no session."""
    sources = LogSources.read(locations)
    reasoners: dict[str, SessionReasoner] = {}
    for record in sorted(sources.recalls + sources.activity, key=lambda r: parse_moment(r["ts"])):
        sid = record.get("session_id")
        if not sid:
            continue
        reasoner = reasoners.setdefault(sid, SessionReasoner(sid))
        if is_context_reset(record):
            reasoner.reset()
        elif record.get("injected"):
            reasoner.paste(record)
    followers = [Follower(locations.recall_log), Follower(locations.activity_log),
                 Follower(locations.scrub_log, SCRUB_SOURCE)]
    who = sources.label(session_id) if session_id else "every connected session"
    emit(f"watching {who}; Ctrl-C stops")
    done = 0
    while rounds is None or done < rounds:
        records: list[dict[str, Any]] = []
        for follower in followers:
            records += follower.new_records()
        for record in sorted(records, key=lambda r: parse_moment(r["ts"])):
            if session_id and record.get("session_id") not in (session_id, None):
                continue
            line = live_line(record, sources, reasoners, label=session_id is None)
            if line:
                emit(line)
        done += 1
        if rounds is None or done < rounds:
            sleep(TAIL_POLL_SECONDS)
