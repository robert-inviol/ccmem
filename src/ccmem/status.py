"""What ccmem's hooks, meaning search, index rebuilds, session summaries, cards and
transcript scrubbing did, read from their logs and state files and from the meaning service
itself, and the time-ordered log behind `mem timeline`. The views in ccmem.ui draw it."""

from __future__ import annotations

import json
import os
import statistics
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ccmem.activity import LOCAL_ZONE, Activity, read_jsonl
from ccmem.episodes_store import session_id_of_document

HOOK_COMMAND = "ccmem.hook"
INJECT_ENV = "CCM_INJECT"
RECALL_EVENTS = ("UserPromptSubmit", "PostToolUse")


@dataclass(frozen=True)
class StatusLocations:
    state_dir: Path
    claude_home: Path
    projects_root: Path
    episodes_dir: Path
    notes_index: Path
    sessions_index: Path
    recall_log: Path
    cards_dir: Path
    repeats: Path
    """The repeated-corrections count (ccmem.repeats)."""
    meaning_socket: Path | None = None
    """The meaning service socket; None means meaning.socket_path(state_dir)."""

    @property
    def socket(self) -> Path:
        from ccmem.meaning import socket_path

        return self.meaning_socket or socket_path(self.state_dir)

    @property
    def activity_log(self) -> Path:
        return self.state_dir / "activity.jsonl"

    @property
    def scrub_log(self) -> Path:
        return self.state_dir / "redaction.jsonl"

    @property
    def hook_state_dir(self) -> Path:
        return self.state_dir / "sessions"


# --------------------------------------------------------------------------- moments


def parse_moment(ts: str) -> datetime:
    moment = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=LOCAL_ZONE)


def clock(ts: str) -> str:
    """Like "28 Nov 8:50 pm" in New Zealand time."""
    local = parse_moment(ts).astimezone(LOCAL_ZONE)
    hour = local.hour % 12 or 12
    return f"{local.day} {local:%b} {hour}:{local.minute:02d} {'am' if local.hour < 12 else 'pm'}"


def clock_of_mtime(path: Path) -> str | None:
    if not path.is_file():
        return None
    return clock(datetime.fromtimestamp(path.stat().st_mtime, LOCAL_ZONE).isoformat())


def within(records: list[dict[str, Any]], since: datetime) -> list[dict[str, Any]]:
    return [r for r in records if parse_moment(r["ts"]) >= since]


def meaning_was_down(record: dict[str, Any]) -> bool:
    """True for a recall record whose meaning search the service did not answer."""
    return (record.get("meaning") or {}).get("status") == "down"


def similarity_words(hit: dict[str, Any]) -> str:
    """Like " (meaning 0.81)" for a logged hit with a similarity, else empty."""
    similarity = hit.get("similarity")
    return f" (meaning {similarity:.2f})" if similarity is not None else ""


# --------------------------------------------------------------------------- labels


@dataclass
class SessionNames:
    """A readable label per session id: the name of a running session, else the title of
    its stored summary, else the start of its id."""

    running: dict[str, str] = field(default_factory=dict)
    episodes_dir: Path | None = None

    def label(self, session_id: str) -> str:
        short = session_id[:8]
        name = self.running.get(session_id) or self._stored_title(session_id)
        return f'"{name}" ({short})' if name else short

    def short_label(self, session_id: str, chars: int) -> str:
        """The session's name, or the start of its id, cut to chars."""
        name = self.running.get(session_id) or self._stored_title(session_id) or session_id
        return name if len(name) <= chars else name[:chars - 3].rstrip() + "..."

    def _stored_title(self, session_id: str) -> str | None:
        if self.episodes_dir is None:
            return None
        path = self.episodes_dir / f"{session_id}.json"
        if not path.is_file():
            return None
        stored = json.loads(path.read_text())
        titles = stored.get("titles") or [e["title"] for e in stored.get("episodes", [])]
        return titles[-1] if titles else None


def running_sessions(claude_home: Path) -> list[dict[str, Any]]:
    """The session records of live Claude Code processes."""
    from ccmem.redact_files import running_session_pids

    live = running_session_pids(claude_home)
    records = []
    for path in sorted((claude_home / "sessions").glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("pid") in live.get(record.get("sessionId", ""), set()):
            records.append(record)
    return records


def document_title(notes_index: Path, document_id: str) -> str:
    """The indexed name of a note or summary, or its id when the index lacks it."""
    import sqlite3

    if not notes_index.is_file():
        return document_id
    db = sqlite3.connect(f"file:{notes_index}?mode=ro", uri=True)
    try:
        row = db.execute("SELECT name FROM note WHERE id = ?", (document_id,)).fetchone()
    finally:
        db.close()
    if row is None:
        return document_id
    if session_id_of_document(document_id) is not None:
        return f'summary "{row[0]}"'
    return f"note {Path(document_id).name}"


# --------------------------------------------------------------------------- status


@dataclass
class HookInstall:
    events: list[str]
    injection_on: bool


@dataclass
class LiveSession:
    session_id: str
    label: str
    started: str
    hook_loaded: bool
    searches: int
    pasted: int


@dataclass
class IndexState:
    built: str | None
    memory_notes: int
    summary_documents: int
    out_of_date: bool
    rebuilds: int
    failures: list[str]


@dataclass
class SummaryState:
    sessions_summarised: int
    sessions_with_summaries: int
    items: dict[str, int]
    waiting: int
    waiting_running: int
    unreadable: list[str]
    runs: int
    cost_usd: float
    failures: list[str]


@dataclass
class CardState:
    memory_notes: int
    current: int
    stale: int
    missing: int
    runs: int
    written: int
    cost_usd: float
    failures: list[str]


@dataclass
class MeaningServiceState:
    """The service as it answers a ping now, and the meaning search as the hook logged it."""

    running: bool
    info: dict[str, Any] | None
    error: str | None
    down_since: str | None
    """Time of the first search of the current run of searches without meaning search."""
    down_reason: str | None
    searches_with: int
    searches_without: int
    hook_ms_typical: float | None


def hook_install(claude_home: Path) -> HookInstall:
    settings_path = claude_home / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.is_file() else {}
    events = [event for event, groups in (settings.get("hooks") or {}).items()
              if any(HOOK_COMMAND in hook.get("command", "")
                     for group in groups for hook in group.get("hooks", []))]
    injection_on = (settings.get("env") or {}).get(INJECT_ENV) != "0"
    return HookInstall(events=events, injection_on=injection_on)


def hook_state(locations: StatusLocations, session_id: str) -> dict[str, Any] | None:
    path = locations.hook_state_dir / f"{session_id}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def live_sessions(locations: StatusLocations, names: SessionNames) -> list[LiveSession]:
    sessions = []
    for record in running_sessions(locations.claude_home):
        session_id = record["sessionId"]
        state = hook_state(locations, session_id)
        events = (state or {}).get("events", {})
        started = datetime.fromtimestamp(record.get("startedAt", 0) / 1000, LOCAL_ZONE)
        sessions.append(LiveSession(
            session_id=session_id, label=names.label(session_id),
            started=clock(started.isoformat()), hook_loaded=state is not None,
            searches=sum(events.get(event, 0) for event in RECALL_EVENTS),
            pasted=len((state or {}).get("injected", []))))
    return sorted(sessions, key=lambda s: (not s.hook_loaded, s.label))


def meaning_service_state(locations: StatusLocations, records: list[dict[str, Any]]
                          ) -> MeaningServiceState:
    """Ping the service, and read from the recall records how many searches ran with and
    without meaning search and since when it has been down."""
    from ccmem.meaning import MeaningDown, request

    try:
        info: dict[str, Any] | None = request({"op": "ping"}, timeout=2.0,
                                              path=locations.socket)
        error = None
    except MeaningDown as failure:
        info, error = None, str(failure)
    tried = [r for r in records if (r.get("meaning") or {}).get("status") in ("ok", "down")]
    down_since = down_reason = None
    for record in tried:
        if meaning_was_down(record):
            if down_since is None:
                down_since, down_reason = record["ts"], record["meaning"].get("error")
        else:
            down_since = down_reason = None
    timings = sorted(r["meaning"]["ms"] for r in tried
                     if not meaning_was_down(r) and not r["meaning"].get("cached")
                     and "ms" in r["meaning"])
    return MeaningServiceState(
        running=info is not None, info=info, error=error, down_since=down_since,
        down_reason=down_reason,
        searches_with=sum(1 for r in tried if not meaning_was_down(r)),
        searches_without=sum(1 for r in tried if meaning_was_down(r)),
        hook_ms_typical=statistics.median(timings) if timings else None)


def index_out_of_date(locations: StatusLocations) -> bool:
    """True when a memory note or stored summary changed after the index was built."""
    if not locations.notes_index.is_file():
        return True
    built = locations.notes_index.stat().st_mtime_ns
    sources = [*locations.episodes_dir.glob("*.json"),
               *(p for p in locations.projects_root.glob("*/memory/*.md") if p.name != "MEMORY.md")]
    return any(p.stat().st_mtime_ns > built for p in sources)


def index_state(locations: StatusLocations, activity: list[dict[str, Any]]) -> IndexState:
    import sqlite3

    memory_notes = summary_documents = 0
    if locations.notes_index.is_file():
        db = sqlite3.connect(f"file:{locations.notes_index}?mode=ro", uri=True)
        try:
            for (document_id,) in db.execute("SELECT id FROM note"):
                if session_id_of_document(document_id) is None:
                    memory_notes += 1
                else:
                    summary_documents += 1
        finally:
            db.close()
    return IndexState(
        built=clock_of_mtime(locations.notes_index), memory_notes=memory_notes,
        summary_documents=summary_documents, out_of_date=index_out_of_date(locations),
        rebuilds=sum(1 for r in activity if r["activity"] == Activity.INDEX_BUILT),
        failures=[f"{clock(r['ts'])} {r.get('target')}: {r.get('error')}"
                  for r in activity if r["activity"] == Activity.INDEX_FAILED])


def summary_state(locations: StatusLocations, activity: list[dict[str, Any]],
                  running_ids: set[str], names: SessionNames) -> SummaryState:
    summarised = with_summaries = 0
    items: Counter[str] = Counter()
    stored_stats: dict[str, tuple[int, int]] = {}
    for path in locations.episodes_dir.glob("*.json"):
        stored = json.loads(path.read_text())
        summarised += 1
        with_summaries += bool(stored["episodes"])
        items.update(item["kind"] for e in stored["episodes"] for item in e["items"])
        stored_stats[stored["session_id"]] = (stored.get("transcript_size"),
                                              stored.get("transcript_mtime_ns"))
    waiting = waiting_running = 0
    unreadable = []
    for transcript in locations.projects_root.glob("*/*.jsonl"):
        try:
            stat = transcript.stat()
        except OSError:
            continue
        unchanged = stored_stats.get(transcript.stem) == (stat.st_size, stat.st_mtime_ns)
        if not stat.st_size or unchanged:
            continue
        if not os.access(transcript, os.R_OK):
            unreadable.append(str(transcript))
        elif transcript.stem in running_ids:
            waiting_running += 1
        else:
            waiting += 1
    runs = [r for r in activity if r["activity"] == Activity.EXTRACTION]
    return SummaryState(
        sessions_summarised=summarised, sessions_with_summaries=with_summaries,
        items=dict(items.most_common()), waiting=waiting, waiting_running=waiting_running,
        unreadable=unreadable,
        runs=len(runs), cost_usd=round(sum(r.get("cost_usd", 0.0) for r in runs), 2),
        failures=[f"{clock(r['ts'])} {names.label(r['session_id'])}: {r.get('error')}"
                  for r in runs if r.get("status") == "failed"])


def card_state(locations: StatusLocations, activity: list[dict[str, Any]]) -> CardState:
    """How many memory notes have a card for their current text, and the card runs in the
    window."""
    from ccmem.cards import CardStatus, card_status, read_card
    from ccmem.paths import note_id_for

    statuses: Counter[CardStatus] = Counter()
    for note in locations.projects_root.glob("*/memory/*.md"):
        if note.name == "MEMORY.md":
            continue
        note_id = note_id_for(f"{note.parent.parent.name}/memory", note.name)
        statuses[card_status(read_card(locations.cards_dir, note_id),
                             note.read_text(encoding="utf-8"))] += 1
    runs = [r for r in activity if r["activity"] == Activity.CARDS_WRITTEN]
    failures = [f"{clock(r['ts'])} {r['error']}" for r in runs if r.get("error")]
    failures += [f"{clock(r['ts'])} {failure}" for r in runs for failure in r.get("failures", [])]
    return CardState(
        memory_notes=sum(statuses.values()), current=statuses[CardStatus.CURRENT],
        stale=statuses[CardStatus.STALE], missing=statuses[CardStatus.MISSING], runs=len(runs),
        written=sum(r.get("written", 0) for r in runs),
        cost_usd=round(sum(r.get("cost_usd", 0.0) for r in runs), 3), failures=failures)


def error_files(state_dir: Path) -> dict[str, str]:
    """Last line of each non-empty background error file."""
    found = {}
    for path in sorted(state_dir.glob("*.err")):
        lines = path.read_text(errors="replace").strip().splitlines()
        if lines:
            found[path.name] = lines[-1]
    return found


# --------------------------------------------------------------------------- log


@dataclass
class LogLine:
    ts: str
    text: str


def activity_line(record: dict[str, Any], names: SessionNames) -> str:
    session = names.label(record["session_id"]) if record.get("session_id") else ""
    match record["activity"]:
        case Activity.SESSION_START:
            extras = [f"source {record.get('source')}"]
            if record.get("index_refresh"):
                extras.append("index rebuild started")
            if record.get("extraction"):
                extras.append("summarising so far")
            return f"session started  {session} ({', '.join(extras)})"
        case Activity.SESSION_END:
            return f"session ended    {session} ({record.get('reason')})"
        case Activity.NO_TRANSCRIPT:
            return f"not summarised   {session}: ran without a transcript, pastes not judged"
        case Activity.INDEX_REFRESH_STARTED:
            return f"index rebuild    started ({record.get('scope')}): {record.get('reason')}"
        case Activity.INDEX_BUILT if record.get("target") == "notes":
            return (f"index rebuilt    {record.get('memory_notes')} memory notes, "
                    f"{record.get('summary_documents')} summary documents, "
                    f"{record.get('seconds')} s ({record.get('reason')})")
        case Activity.INDEX_BUILT:
            return (f"session list     rebuilt, {record.get('sessions')} sessions, "
                    f"{record.get('seconds')} s ({record.get('reason')})")
        case Activity.INDEX_FAILED:
            return f"index rebuild    FAILED ({record.get('target')}): {record.get('error')}"
        case Activity.EXTRACTION if record.get("status") == "failed":
            return f"summary          FAILED {session}: {record.get('error')}"
        case Activity.EXTRACTION if record.get("status") == "too short":
            return f"summary          skipped {session}: under 2 typed prompts"
        case Activity.EXTRACTION:
            items = ", ".join(f"{n} {kind.replace('_', ' ')}"
                              for kind, n in record.get("items", {}).items())
            return (f"summarised       {session}: {record.get('episodes')} summaries ({items}), "
                    f"${record.get('cost_usd', 0):.3f}, {record.get('seconds')} s")
        case Activity.CARDS_WRITTEN if record.get("error"):
            return f"cards            FAILED ({record.get('reason')}): {record.get('error')}"
        case Activity.MEANING_SERVICE_STARTED:
            return (f"meaning search   service started (pid {record.get('pid')}): "
                    f"{record.get('model')} on {record.get('device')}, "
                    f"{record.get('vectors')} vectors, {record.get('seconds')} s")
        case Activity.MEANING_SERVICE_STOPPED:
            return f"meaning search   service STOPPED (pid {record.get('pid')}, {record.get('signal')})"
        case Activity.VECTORS_BUILT:
            return (f"vectors built    {record.get('embedded')} embedded, {record.get('kept')} "
                    f"kept, {record.get('removed')} removed; {record.get('units')} units for "
                    f"{record.get('documents')} documents, {record.get('seconds')} s "
                    f"({record.get('reason')})")
        case Activity.VECTORS_FAILED:
            return f"vectors          FAILED ({record.get('reason')}): {record.get('error')}"
        case Activity.CARDS_WRITTEN:
            failed = (f", {record.get('failed')} FAILED: " + "; ".join(record["failures"])
                      if record.get("failures") else "")
            return (f"cards written    {record.get('written')} new or changed, "
                    f"{record.get('unchanged')} unchanged, {record.get('removed')} removed"
                    f"{failed}, ${record.get('cost_usd', 0):.3f}, {record.get('seconds')} s "
                    f"({record.get('reason')})")
        case Activity.NOTE_WRITTEN:
            return (f"note written     {session}: {record.get('tool')} "
                    f"{record.get('note')}, index rebuild started")
        case Activity.OUTCOMES_JUDGED:
            failed = f", {len(record['failures'])} FAILED" if record.get("failures") else ""
            return (f"pastes judged    {session}: {record.get('used')} used, "
                    f"{record.get('ignored')} ignored, {record.get('contradicted')} "
                    f"contradicted{failed}, ${record.get('cost_usd', 0):.3f}, "
                    f"{record.get('seconds')} s")
        case Activity.MEMORY_CHECKED:
            failed = f", {len(record['failures'])} FAILED" if record.get("failures") else ""
            return (f"repeats checked  {record.get('checked')} notes: {record.get('merges')} "
                    f"merged, {record.get('contradictions')} contradictions, "
                    f"{record.get('resolved')} resolved{failed}, "
                    f"${record.get('cost_usd', 0):.3f}, {record.get('seconds')} s "
                    f"({record.get('trigger')})")
        case Activity.RESTATEMENTS_CHECKED:
            failed = f", {len(record['failures'])} FAILED" if record.get("failures") else ""
            return (f"restates checked {record.get('checked')} summary items: "
                    f"{record.get('restated')} restate a note{failed}, "
                    f"${record.get('cost_usd', 0):.3f}, {record.get('seconds')} s "
                    f"({record.get('reason')})")
        case Activity.JOB_START_FAILED:
            return f"job              FAILED to start {record.get('unit')}: {record.get('error')}"
        case Activity.MERGE_UNDONE:
            return (f"merge undone     {record.get('merge_id')}: {record.get('restored')} "
                    f"notes restored next to {record.get('survivor')}")
    return f"{record['activity']} {session}"


def recall_line(record: dict[str, Any], names: SessionNames, notes_index: Path) -> str:
    session = names.label(record["session_id"])
    down = " [MEANING SEARCH DOWN]" if meaning_was_down(record) else ""
    hits = {hit["note_id"]: hit for hit in record.get("hits", [])}
    if record.get("injected"):
        no_card = {d for d, hit in hits.items() if hit.get("card") in ("none", "stale")}
        documents = ", ".join(document_title(notes_index, d)
                              + (" (no card: its description)" if d in no_card else "")
                              + similarity_words(hits.get(d, {}))
                              for d in record["injected"])
        return f"PASTED           into {session}: {documents}{down}"
    if not record.get("hits"):
        return f"searched         {session} after {record['event']}: nothing found{down}"
    top = record["hits"][0]
    why = ("strong, but already shown or from this session" if top.get("passes_gate")
           else "match too weak" if "passes_gate" in top else "logged before gate details")
    return (f"searched         {session} after {record['event']}: best "
            f"{document_title(notes_index, top['note_id'])}{similarity_words(top)}, "
            f"not pasted ({why}){down}")


def scrub_line(record: dict[str, Any], names: SessionNames) -> str:
    files = record.get("files", [])
    return (f"scrubbed         {names.label(record['session_id'])}: {record['status']}, "
            f"{len(files)} files")


def gather_log(locations: StatusLocations, hours: int, searches: bool) -> list[LogLine]:
    since = datetime.now(LOCAL_ZONE) - timedelta(hours=hours)
    names = SessionNames(running={r["sessionId"]: r["name"]
                                  for r in running_sessions(locations.claude_home)
                                  if r.get("name")},
                         episodes_dir=locations.episodes_dir)
    lines = [LogLine(r["ts"], activity_line(r, names))
             for r in within(read_jsonl(locations.activity_log), since)]
    lines += [LogLine(r["ts"], recall_line(r, names, locations.notes_index))
              for r in within(read_jsonl(locations.recall_log), since)
              if searches or r.get("injected")]
    lines += [LogLine(r["ts"], scrub_line(r, names))
              for r in within(read_jsonl(locations.scrub_log), since)]
    return sorted(lines, key=lambda line: parse_moment(line.ts))


def render_log(lines: list[LogLine]) -> str:
    if not lines:
        return "nothing logged in this window"
    return "\n".join(f"{clock(line.ts):>16}  {line.text}" for line in lines)
