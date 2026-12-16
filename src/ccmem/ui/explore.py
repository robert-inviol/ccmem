"""`mem explore` and `mem try` in a terminal: a textual app with two tabs.

Sessions: pick a session on the left, then one of its pastes; the right shows what started
it, whether it was used, and the full pasted text. Try a search: type a line as if
prompting Claude and see every candidate with its scores and the text that would be pasted.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from rich.console import Group
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Footer, Input, Static, TabbedContent, TabPane

from ccmem.repl import RecallRepl
from ccmem.sessionlog import LogSources
from ccmem.ui import outcomes
from ccmem.ui.sessions import (
    Miss,
    Paste,
    SessionPage,
    gather_session,
    gather_session_list,
)
from ccmem.ui.theme import STYLE, Ui, when
from ccmem.ui.tryout import TryResult, answer, render_try

EXPLORE_DAYS = 30
SESSIONS_TAB = "sessions"
TRY_TAB = "try"


class MemExplorer(App[None]):
    """Browse what memory gave each session, and try the search."""

    TITLE = "ccmem explore"
    CSS = """
    Screen { background: #15181d; }
    #session-list { width: 58; border-right: solid #2c3139; }
    #pastes { height: 45%; border-bottom: solid #2c3139; }
    #paste-detail { padding: 0 1; }
    #try-input { margin: 0 0 1 0; border: tall #3a4150; }
    #try-output { padding: 0 1; }
    DataTable { background: #15181d; }
    DataTable > .datatable--cursor { background: #2b3a4a; }
    DataTable > .datatable--header { background: #1c2026; color: #b9bec7; }
    """
    BINDINGS: ClassVar[list[Binding]] = [
        Binding("q", "quit", "quit"),
        Binding("1", "show_tab('sessions')", "sessions"),
        Binding("2", "show_tab('try')", "try a search"),
        Binding("a", "toggle_misses", "searches that pasted nothing"),
        Binding("d", "toggle_details", "details"),
        Binding("ctrl+r", "reset_try", "start the search over"),
    ]

    def __init__(self, sources: LogSources, initial: str = SESSIONS_TAB,
                 first_line: str | None = None) -> None:
        super().__init__()
        self.sources = sources
        self.initial = initial
        self.first_line = first_line
        self.ui = Ui(plain=False, width=100)
        self.pages: dict[str, SessionPage] = {}
        self.current: SessionPage | None = None
        self.entries: list[Paste | Miss] = []
        self.show_misses = False
        self.details = False
        self.repl = RecallRepl(sources.locations.notes_index)
        self.last_try: TryResult | None = None

    # ------------------------------------------------------------------ layout

    def compose(self) -> ComposeResult:
        with TabbedContent(initial=self.initial):
            with TabPane("Sessions", id=SESSIONS_TAB), Horizontal():
                yield DataTable(id="session-list", cursor_type="row", zebra_stripes=True)
                with Vertical():
                    yield DataTable(id="pastes", cursor_type="row")
                    with VerticalScroll():
                        yield Static(id="paste-detail")
            with TabPane("Try a search", id=TRY_TAB), Vertical():
                yield Input(placeholder="type a line as if prompting Claude; "
                            "/tool <command or path> adds a tool call", id="try-input")
                with VerticalScroll():
                    yield Static(id="try-output")
        yield Footer()

    def on_mount(self) -> None:
        sessions = self.query_one("#session-list", DataTable)
        sessions.add_columns("", "session", "last", "pastes")
        listing = gather_session_list(self.sources, EXPLORE_DAYS).sessions
        for row in sorted(listing, key=lambda r: (not r.pastes, not r.running)):
            mark = Text("●", STYLE["good"] if row.connected else STYLE["warn"])
            sessions.add_row(mark, (row.name or row.session_id[:8])[:30],
                             when(row.last_activity) if row.last_activity else "-",
                             Text(str(row.pastes), STYLE["paste"]) if row.pastes else "",
                             key=row.session_id)
        pastes = self.query_one("#pastes", DataTable)
        pastes.add_columns("when", "", "memory", "outcome")
        self.query_one("#paste-detail", Static).update(
            Text("Pick a session on the left, then a paste.", STYLE["dim"]))
        self.query_one("#try-output", Static).update(Text(
            "Type a line and press enter. Each memory pastes once per session, as in a real "
            "session; ctrl+r starts over.", STYLE["dim"]))
        if self.first_line:
            self.run_try(self.first_line)
        if self.initial == TRY_TAB:
            self.query_one("#try-input", Input).focus()

    # ------------------------------------------------------------------ sessions

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "session-list" and event.row_key.value:
            self.open_session(event.row_key.value)
        elif event.data_table.id == "pastes" and event.row_key.value is not None:
            self.show_entry(int(event.row_key.value))

    def open_session(self, session_id: str) -> None:
        page = self.pages.get(session_id)
        if page is None:
            page = self.pages[session_id] = gather_session(self.sources, session_id, full=True)
        self.current = page
        self.fill_pastes()

    def fill_pastes(self) -> None:
        table = self.query_one("#pastes", DataTable)
        table.clear()
        page = self.current
        if page is None:
            return
        self.entries = [e for e in page.timeline if isinstance(e, Paste) or self.show_misses]
        for position, entry in enumerate(self.entries):
            if isinstance(entry, Paste):
                style = entry.outcome if entry.outcome in outcomes.OUTCOMES else "dim"
                table.add_row(when(entry.ts), Text("●", STYLE["paste"]),
                              Text(entry.title, STYLE.get(entry.kind, "")),
                              Text(entry.outcome, STYLE[style]), key=str(position))
            else:
                table.add_row(when(entry.ts), Text("·", STYLE["dim"]),
                              Text(f"nothing pasted; best {entry.best}", STYLE["dim"]),
                              Text(entry.reason, STYLE["dim"]), key=str(position))
        detail = self.query_one("#paste-detail", Static)
        if not self.entries:
            detail.update(Text("Nothing was pasted into this session. Press a to see its "
                               "searches.", STYLE["dim"]))
        else:
            self.show_entry(0)

    def show_entry(self, position: int) -> None:
        if position >= len(self.entries):
            return
        entry = self.entries[position]
        lines: list[Text] = [Text(when(entry.ts), STYLE["dim"])]
        if isinstance(entry, Miss):
            lines += [Text(f"Nothing pasted after {entry.trigger}"),
                      Text(f"best candidate: {entry.best}"), Text(f"why not: {entry.reason}")]
            if entry.repeats > 1:
                lines.append(Text(f"{entry.repeats} searches like this until "
                                  f"{when(entry.last_ts or entry.ts)}", STYLE["dim"]))
        else:
            style = entry.outcome if entry.outcome in outcomes.OUTCOMES else "dim"
            lines += [Text(entry.title, "bold " + STYLE.get(entry.kind, "")),
                      Text.assemble(("after ", STYLE["label"]), entry.trigger),
                      Text.assemble(("outcome ", STYLE["label"]), (entry.outcome, STYLE[style]))]
            if entry.outcome_reason:
                lines.append(Text(entry.outcome_reason, STYLE["dim"]))
            if self.details:
                relevance = (f"{entry.relevance:.2f}" if entry.relevance is not None
                             else outcomes.NOT_RECORDED)
                lines.append(Text(f"relevance probability {relevance}   document "
                                  f"{entry.document_id}", STYLE["dim"]))
            if entry.text_note:
                lines.append(Text(entry.text_note, STYLE["warn"]))
            lines.append(Text(""))
            lines.append(Text(entry.text or "(text not available)"))
        self.query_one("#paste-detail", Static).update(Group(*lines))

    def action_toggle_misses(self) -> None:
        self.show_misses = not self.show_misses
        self.fill_pastes()

    def action_toggle_details(self) -> None:
        self.details = not self.details
        if self.last_try:
            self.show_try(self.last_try)
        table = self.query_one("#pastes", DataTable)
        if self.entries:
            self.show_entry(table.cursor_row)

    def action_show_tab(self, tab: str) -> None:
        self.query_one(TabbedContent).active = tab
        if tab == TRY_TAB:
            self.query_one("#try-input", Input).focus()

    # ------------------------------------------------------------------ try

    def on_input_submitted(self, event: Input.Submitted) -> None:
        line = event.value.strip()
        event.input.value = ""
        if line:
            self.run_try(line)

    def run_try(self, line: str) -> None:
        output = self.query_one("#try-output", Static)
        reply = answer(self.repl, line)
        if isinstance(reply, TryResult):
            self.last_try = reply
            self.show_try(reply)
        elif reply is None:
            self.action_reset_try()
        elif reply:
            output.update(Text(reply, STYLE["dim"]))

    def show_try(self, result: TryResult) -> None:
        self.query_one("#try-output", Static).update(
            Group(*render_try(result, self.ui, self.details)))

    def action_reset_try(self) -> None:
        self.repl = RecallRepl(Path(self.sources.locations.notes_index))
        self.last_try = None
        self.query_one("#try-output", Static).update(
            Text("Started over: no prompt, no tool calls, nothing pasted yet.", STYLE["dim"]))


def run_explorer(sources: LogSources, initial: str = SESSIONS_TAB,
                 first_line: str | None = None) -> None:
    MemExplorer(sources, initial, first_line).run()
