"""`mem sessions` and `mem session <name>`: which sessions are connected to the hook, and
for one session what memory it was given (each paste, what started it, whether it was used)
and what it left behind (its summary, the notes it read or wrote)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import RenderableType
from rich.text import Text

from ccmem import sessionlog
from ccmem.sessionlog import Entry, LogSources, SessionLookupError, SessionRow
from ccmem.ui import outcomes
from ccmem.ui.documents import describe
from ccmem.ui.theme import ITEM_ORDER, Ui, item_word, plural, when

NOTE_ROWS = 15


class SessionNotFound(LookupError):
    """No session, or more than one, matches what was typed."""


# --------------------------------------------------------------------------- list


def gather_session_list(sources: LogSources, days: int) -> sessionlog.SessionList:
    return sessionlog.gather_sessions(sources, hours=24 * days)


def render_session_list(result: sessionlog.SessionList, ui: Ui) -> list[RenderableType]:
    running = [s for s in result.sessions if s.running]
    connected = sum(1 for s in running if s.connected)
    out: list[RenderableType] = [ui.heading(
        f"Sessions: {len(running)} open, {connected} connected",
        f"plus {len(result.sessions) - len(running)} ended in the last "
        f"{plural(result.hours // 24, 'day')}")]
    table = ui.table("", "session", "id", "folder", "last active", "searches", "pastes",
                     right=("searches", "pastes"))
    for s in result.sessions:
        if s.connected:
            state = ui.styled("●" if not ui.plain else "connected", "good" if s.running else "dim")
        else:
            state = ui.styled("○" if not ui.plain else "restart", "warn")
        table.add_row(state, Text(s.name or "-", "bold" if s.running and not ui.plain else ""),
                      ui.styled(s.session_id[:8], "dim"), ui.styled(s.folder, "dim"),
                      when(s.last_activity) if s.last_activity else "-",
                      str(s.searches) if s.connected else "",
                      ui.styled(s.pastes, "paste") if s.pastes else ("0" if s.connected else ""))
    out.append(table if result.sessions else ui.styled("no sessions", "dim"))
    if not ui.plain:
        out.append(ui.styled("● connected   ○ open since before the hook was installed: "
                             "restart it to connect", "dim"))
    return out


# --------------------------------------------------------------------------- one session


@dataclass
class Paste:
    ts: str
    trigger: str
    document_id: str
    title: str
    kind: str
    text: str | None
    text_note: str | None
    outcome: str
    outcome_reason: str | None
    relevance: float | None
    meaning_down: bool


@dataclass
class Miss:
    ts: str
    last_ts: str | None
    repeats: int
    trigger: str
    best: str
    reason: str
    meaning_down: bool


@dataclass
class SummaryPart:
    title: str
    goal: str
    outcome: str
    items: list[dict[str, str]]


@dataclass
class TouchedNote:
    note_id: str
    relation: str
    count: int
    title: str = ""


@dataclass
class SessionPage:
    session: SessionRow
    started: str | None
    prompts: int | None
    tool_calls: int | None
    summary: list[SummaryPart]
    timeline: list[Paste | Miss]
    notes: list[TouchedNote] = field(default_factory=list)

    @property
    def pastes(self) -> list[Paste]:
        return [e for e in self.timeline if isinstance(e, Paste)]


def resolve(sources: LogSources, query: str) -> str:
    """A session by full id, id start, or name; sessions without hook activity are found
    by id start in the session list."""
    try:
        return sessionlog.resolve_session(sources, query)
    except SessionLookupError as error:
        listed = session_list_ids(sources.locations.sessions_index, query)
        if len(listed) == 1:
            return listed[0]
        raise SessionNotFound(str(error)) from error


def session_list_ids(sessions_index: Path, prefix: str) -> list[str]:
    if not sessions_index.is_file() or not prefix:
        return []
    db = sqlite3.connect(f"file:{sessions_index}?mode=ro", uri=True)
    try:
        return [r[0] for r in db.execute(
            "SELECT session_id FROM session WHERE session_id LIKE ?",
            (f"{prefix}%",))]
    finally:
        db.close()


def listed_session(sessions_index: Path, session_id: str
                   ) -> tuple[tuple[Any, ...] | None, list[TouchedNote]]:
    """(first_ts, prompts, tool_calls, cwd) from the session list, and the notes it
    touched."""
    if not sessions_index.is_file():
        return None, []
    db = sqlite3.connect(f"file:{sessions_index}?mode=ro", uri=True)
    try:
        row = db.execute("SELECT first_ts, prompts, tool_calls, cwd FROM session "
                         "WHERE session_id = ?", (session_id,)).fetchone()
        notes = [TouchedNote(note_id=n, relation=r, count=c) for n, r, c in db.execute(
            "SELECT note_id, relation, count FROM note_session WHERE session_id = ? "
            "ORDER BY CASE relation WHEN 'wrote' THEN 0 WHEN 'edited' THEN 1 WHEN 'read' THEN 2 "
            "WHEN 'recalled' THEN 3 ELSE 4 END, count DESC", (session_id,))]
    except sqlite3.Error:
        return None, []
    finally:
        db.close()
    return row, notes


def read_summary(episodes_dir: Path, session_id: str) -> list[SummaryPart]:
    path = episodes_dir / f"{session_id}.json"
    if not path.is_file():
        return []
    episodes = json.loads(path.read_text()).get("episodes") or []
    return [SummaryPart(title=e.get("title", ""), goal=e.get("goal", ""),
                        outcome=e.get("outcome", ""),
                        items=[{"kind": i.get("kind", ""), "text": i.get("text", "")}
                               for i in e.get("items", [])])
            for e in episodes]


def entry_record(sources: LogSources, session_id: str, entry: Entry) -> dict[str, Any] | None:
    for record in sources.recalls:
        if record.get("session_id") == session_id and record["ts"] == entry.ts and (
                not entry.pasted or record.get("injected")):
            return record
    return None


def gather_session(sources: LogSources, query: str, full: bool) -> SessionPage:
    session_id = resolve(sources, query)
    history = sessionlog.gather_history(sources, session_id, full=full, pasted_only=False)
    judged = outcomes.outcome_by_paste(outcomes.judgements(sources.recalls + sources.activity))
    pasted_ids = [d.document_id for e in history.entries for d in e.pasted]
    info = describe(sources.locations.notes_index, pasted_ids)
    timeline: list[Paste | Miss] = []
    for entry in history.entries:
        if not entry.pasted:
            timeline.append(Miss(ts=entry.ts, last_ts=entry.last_ts, repeats=entry.repeats,
                                 trigger=entry.trigger, best=entry.best or "",
                                 reason=entry.reason or "", meaning_down=entry.meaning_down))
            continue
        record = entry_record(sources, session_id, entry) or {}
        hits = {h["note_id"]: h for h in record.get("hits", [])}
        for document in entry.pasted:
            judgement = (judged.get((record.get("id"), document.document_id))
                         or judged.get((session_id, document.document_id)))
            timeline.append(Paste(
                ts=entry.ts, trigger=entry.trigger, document_id=document.document_id,
                title=document.title, kind=info[document.document_id].kind,
                text=document.text, text_note=document.note,
                outcome=judgement.outcome if judgement else outcomes.NOT_RECORDED,
                outcome_reason=judgement.reason if judgement else None,
                relevance=outcomes.relevance(hits.get(document.document_id, {})),
                meaning_down=entry.meaning_down))
    listed, notes = listed_session(sources.locations.sessions_index, session_id)
    row = history.session
    if listed and row.folder == "-":
        row.folder = sessionlog.short_folder(listed[3])
    titles = describe(sources.locations.notes_index, [n.note_id for n in notes])
    for note in notes:
        note.title = titles[note.note_id].title
    return SessionPage(
        session=row, started=listed[0] if listed else None,
        prompts=listed[1] if listed else None, tool_calls=listed[2] if listed else None,
        summary=read_summary(sources.locations.episodes_dir, session_id),
        timeline=timeline, notes=notes)


def outcome_text(ui: Ui, paste: Paste) -> Text:
    style = paste.outcome if paste.outcome in outcomes.OUTCOMES else "dim"
    return ui.styled(paste.outcome, style)


def render_session(page: SessionPage, ui: Ui, full: bool, searches: bool,
                   details: bool) -> list[RenderableType]:
    s = page.session
    title = Text(s.name or s.session_id[:8], "" if ui.plain else "bold #f3ead8")
    title.append(f"  {s.session_id}", "" if ui.plain else "#8a8f98")
    state = {(True, True): "open, connected", (True, False):
             "open, not connected (restart it to load the hook)",
             (False, True): "ended", (False, False): "ended, ran without the hook"}[
        (s.running, s.connected)]
    counts = [state, f"{s.searches:,} searches", plural(len(page.pastes), "paste")]
    if page.prompts is not None:
        counts.append(f"{page.prompts} prompts, {page.tool_calls} tool calls")
    out: list[RenderableType] = [title, ui.styled(f"{s.folder}   " + ", ".join(counts), "dim")]

    misses = [e for e in page.timeline if isinstance(e, Miss)]
    missed = sum(m.repeats for m in misses)
    out.append(ui.heading(
        f"Given from memory: {plural(len(page.pastes), 'paste')}",
        f"{plural(missed, 'other search', 'other searches')} found matches that were not "
        "pasted" if not searches and missed else None))
    shown = [e for e in page.timeline if isinstance(e, Paste) or searches]
    if not shown:
        out.append(ui.styled("nothing was pasted into this session", "dim"))
    for entry in shown:
        stamp = ui.styled(f"{when(entry.ts):>16}  ", "dim")
        down = ui.styled(f"  {sessionlog.MEANING_DOWN_MARK}", "warn") \
            if entry.meaning_down else Text("")
        if isinstance(entry, Paste):
            line = Text.assemble(stamp, ui.styled("pasted ", "paste"),
                                 ui.styled(entry.title, entry.kind), "  ",
                                 outcome_text(ui, entry), down)
            out.append(line)
            out.append(ui.styled(f"{'':18}after {entry.trigger}", "dim"))
            if entry.outcome_reason:
                out.append(ui.styled(f"{'':18}why {entry.outcome}: {entry.outcome_reason}", "dim"))
            if details:
                relevance = (f"{entry.relevance:.2f}" if entry.relevance is not None
                             else outcomes.NOT_RECORDED)
                out.append(ui.styled(f"{'':18}relevance probability: {relevance}", "dim"))
            if full:
                if entry.text_note:
                    out.append(ui.styled(f"{'':18}({entry.text_note})", "warn"))
                for text_line in (entry.text or "").splitlines():
                    out.append(Text.assemble(ui.styled(f"{'':18}│ ", "dim"), text_line))
            continue
        span = (f" ({entry.repeats} searches to {when(entry.last_ts)})"
                if entry.repeats > 1 and entry.last_ts else "")
        out.append(Text.assemble(stamp, ui.styled("nothing pasted", "dim"),
                                 f" after {entry.trigger}{span}", down))
        out.append(ui.styled(f"{'':18}best: {entry.best} ({entry.reason})", "dim"))
    hints = (["--full shows the pasted text"] if page.pastes and not full else []) + (
        ["--searches lists the searches that pasted nothing"] if missed and not searches else [])
    if hints:
        out.append(ui.styled("; ".join(hints), "dim"))

    if page.summary:
        out.append(ui.heading("Its summary", "what this session found and decided"))
        for part in page.summary:
            out.append(Text(part.title, "" if ui.plain else "bold #c18fd6"))
            if part.goal:
                out.append(Text.assemble(ui.styled("goal     ", "label"), part.goal))
            if part.outcome:
                out.append(Text.assemble(ui.styled("outcome  ", "label"), part.outcome))
            if full:
                for item in part.items:
                    out.append(Text.assemble(
                        ui.styled(f"  {item_word(item['kind']):<12}", item["kind"]),
                        item["text"]))
            else:
                counts: dict[str, int] = {}
                for item in part.items:
                    counts[item["kind"]] = counts.get(item["kind"], 0) + 1
                order = [k for k in ITEM_ORDER if k in counts] + [
                    k for k in counts if k not in ITEM_ORDER]
                out.append(Text.assemble(ui.styled("items    ", "label"), *[
                    piece for k in order for piece in (
                        ui.styled(f"{counts[k]} {item_word(k)}", k), Text("  "))]))
    if page.notes:
        out.append(ui.heading("Notes it touched", f"{len(page.notes)} in all"
                              if len(page.notes) > NOTE_ROWS else None))
        table = ui.table("note", "how", "times", right=("times",))
        for note in page.notes[:NOTE_ROWS]:
            table.add_row(note.title or note.note_id, note.relation, str(note.count))
        out.append(table)
    return out
