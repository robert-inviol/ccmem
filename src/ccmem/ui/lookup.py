"""`mem search`, `mem note` and `mem entity`: find notes by words, read one note with its
sessions and how often it was pasted, and find what names a ticket or PR."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import RenderableType
from rich.padding import Padding
from rich.text import Text

from ccmem.episodes_store import session_id_of_document
from ccmem.sessionlog import LogSources, short_folder
from ccmem.ui import outcomes
from ccmem.ui.documents import DocumentInfo
from ccmem.ui.theme import Ui, note_kind, plural, when

if TYPE_CHECKING:
    from ccmem.cli import EntityResult, NoteDetail, SearchResult, SessionLink

_MATCH = re.compile(r"\[([^\]]+)\]")
SESSION_ROWS = 12


def highlighted(ui: Ui, snippet: str) -> Text:
    """A search snippet with its [matched] words in colour; plain output keeps the brackets."""
    if ui.plain:
        return Text(snippet)
    text, position = Text(), 0
    for match in _MATCH.finditer(snippet):
        text.append(snippet[position:match.start()])
        text.append(match.group(1), "bold #f2c14e")
        position = match.end()
    text.append(snippet[position:])
    return text


def session_table(ui: Ui, links: list[SessionLink]) -> RenderableType:
    table = ui.table("last", "how", "session", "id")
    for link in links:
        table.add_row(ui.styled(when(link.last) if link.last else "-", "dim"),
                      ui.styled(", ".join(link.relations), "label"),
                      link.title or "", ui.styled(link.session_id[:8], "dim"))
    return table


def render_search(result: SearchResult, titles: dict[str, DocumentInfo], ui: Ui,
                  details: bool) -> list[RenderableType]:
    out: list[RenderableType] = [ui.heading(
        f"{plural(len(result.hits), 'note')} for \"{result.query}\"",
        "mem note <name> opens one; mem try shows what the hook would paste")]
    for notice in result.notices:
        out.append(ui.styled(notice, "warn"))
    for hit in result.hits:
        summary = session_id_of_document(hit.note_id) is not None
        info = titles[hit.note_id]
        title = Text.assemble(ui.styled(f"{hit.rank:>2}  ", "dim"),
                              ui.styled(info.title, info.kind))
        if not summary:
            title.append(f"  {hit.folder}", "" if ui.plain else "#8a8f98")
        if details:
            title.append(f"  rank score {hit.score}", "" if ui.plain else "#8a8f98")
        out += [Text(""), title]
        if hit.description and not summary:
            out.append(Text.assemble("    ", hit.description))
        out.append(Text.assemble("    ", highlighted(ui, hit.snippet)))
        if hit.entity_hits:
            out.append(ui.styled(f"    names: {', '.join(hit.entity_hits)}", "dim"))
        if hit.sessions:
            out.append(Padding(session_table(ui, hit.sessions), (0, 0, 0, 4)))
        if hit.session_count > len(hit.sessions):
            out.append(ui.styled(f"    and {hit.session_count - len(hit.sessions)} more "
                                 "sessions: mem note " + Path(hit.note_id).stem, "dim"))
    return out


@dataclass
class NoteUse:
    pasted: int
    sessions: int
    last: str | None
    outcomes: dict[str, int] | None
    disputed: list[str] = field(default_factory=list)


def note_use(sources: LogSources, note_id: str) -> NoteUse:
    """How often the hook pasted the note, into how many sessions, and what came of it."""
    records = [r for r in sources.recalls if note_id in (r.get("injected") or [])]
    everything = sources.recalls + sources.activity
    judged = [j for j in outcomes.judgements(everything) if j.document_id == note_id]
    disputed = [d.reason or f"disputed at {when(d.ts)}" for d in outcomes.disputes(everything)
                if d.document_id == note_id]
    counts = Counter(j.outcome for j in judged)
    return NoteUse(pasted=len(records), sessions=len({r["session_id"] for r in records}),
                   last=records[-1]["ts"] if records else None,
                   outcomes={o: counts[o] for o in outcomes.OUTCOMES} if judged else None,
                   disputed=disputed)


def render_note(note: NoteDetail, use: NoteUse, ui: Ui) -> list[RenderableType]:
    kind = note_kind(note.kind)
    out: list[RenderableType] = [Text.assemble(
        ui.styled(Path(note.note_id).name, "title"), "  ", ui.styled(kind, kind))]
    out.append(Text(note.description))
    grid = ui.grid()
    grid.add_row("file", note.path + ("" if note.exists else "  (missing)"))
    grid.add_row("written", when(note.modified) if note.modified else note.as_of or "-")
    pasted = (f"{plural(use.pasted, 'time')} into {plural(use.sessions, 'session')}, last "
              f"{when(use.last)}" if use.pasted else "never")
    grid.add_row("pasted", pasted)
    grid.add_row("helped", ", ".join(f"{n} {o}" for o, n in use.outcomes.items())
                 if use.outcomes else outcomes.NOT_RECORDED)
    for reason in use.disputed:
        grid.add_row(ui.styled("disputed", "disputed"), reason)
    if note.links:
        grid.add_row("links to", ", ".join(note.links))
    if note.backlinks:
        grid.add_row("linked from", ", ".join(Path(b).name for b in note.backlinks))
    for entity_kind, values in note.entities.items():
        grid.add_row(entity_kind, ", ".join(values))
    out += [Text(""), grid]
    out.append(ui.heading(f"Sessions: {len(note.sessions)}", "that wrote, read or mentioned it"))
    if note.sessions:
        out.append(session_table(ui, note.sessions[:SESSION_ROWS]))
    if len(note.sessions) > SESSION_ROWS:
        out.append(ui.styled(f"  and {len(note.sessions) - SESSION_ROWS} more (--json lists all)",
                             "dim"))
    out.append(ui.heading("Text"))
    out.append(Text(note.body))
    return out


def render_entity(result: EntityResult, titles: dict[str, DocumentInfo], ui: Ui
                  ) -> list[RenderableType]:
    out: list[RenderableType] = [ui.heading(f"{result.kind} {result.value}")]
    out.append(ui.heading(f"Notes and summaries: {len(result.notes)}"))
    for note in result.notes:
        info = titles[note.note_id]
        line = ui.styled(info.title, info.kind)
        if info.kind != "summary":
            line.append_text(ui.styled(f"  {note.description}", "dim"))
        out.append(line)
    out.append(ui.heading(f"Sessions: {len(result.sessions)}"))
    table = ui.table("last", "session", "mentions", "folder", right=("mentions",))
    for s in result.sessions:
        table.add_row(ui.styled(when(s.last) if s.last else "-", "dim"),
                      (s.title or s.session_id[:8]) + (" (subagent)" if s.is_subagent else ""),
                      str(s.count), ui.styled(short_folder(s.cwd), "dim"))
    if result.sessions:
        out.append(table)
    return out
