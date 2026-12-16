"""`mem timeline` and `mem tail`: everything ccmem did in time order, and the same
lines live as they happen."""

from __future__ import annotations

import textwrap
from collections.abc import Callable

from rich.console import RenderableType
from rich.text import Text

from ccmem import sessionlog
from ccmem import status as sidecar
from ccmem.status import StatusLocations
from ccmem.ui.theme import Ui, when


TRIGGER_MARK = "  after "
"""Separates a search line's outcome from what started it, which is quoted text."""


def line_style(text: str) -> str:
    """The colour of a log line, from the words the log lines are built with; the quoted
    trigger at the end of a search line does not count."""
    text = text.partition(TRIGGER_MARK)[0]
    if "FAILED" in text or "DOWN" in text:
        return "bad"
    if "STOPPED" in text or "NOT CONNECTED" in text:
        return "warn"
    if "PASTED" in text:
        return "paste"
    if text.lstrip().startswith(("session started", "session ended")):
        return "label"
    return ""


def styled_line(ui: Ui, stamp: str, text: str) -> Text:
    style = line_style(text)
    return Text.assemble(ui.styled(f"{stamp:>16}  ", "dim"),
                         ui.styled(text, style) if style else Text(text))


def render_timeline(lines: list[sidecar.LogLine], ui: Ui) -> list[RenderableType]:
    if not lines:
        return [ui.styled("nothing logged in this window", "dim")]
    return [styled_line(ui, when(line.ts), line.text) for line in lines]


STAMP_COLUMN = 18
"""Characters before a log line's text: the right-aligned time and two spaces."""
WRAPPED_INDENT = 4
"""Extra indent of a wrapped line's continuation, under the line's text."""


def fitted(text: str, width: int) -> list[str]:
    """A line's text in the room left after the time column: a paste or a failure wraps
    under itself, any other line is cut with "..."."""
    room = max(20, width - STAMP_COLUMN)
    if len(text) <= room:
        return [text]
    if line_style(text) in ("paste", "bad", "warn"):
        return textwrap.wrap(text, room, subsequent_indent=" " * WRAPPED_INDENT,
                             break_on_hyphens=False)
    return [text[:room - 3].rstrip() + "..."]


def live_printer(ui: Ui, write: Callable[[str], None]) -> Callable[[str], None]:
    """An emit function for sessionlog.tail that colours each line before writing it, and
    fits it to the terminal's width when writing to one."""

    def emit(line: str) -> None:
        stamp, _, text = line.strip().partition("  ")
        if not text:
            write(ui.render([ui.styled(line, "dim")]))
            return
        text = text.strip()
        parts = fitted(text, ui.width) if ui.terminal else [text]
        style = line_style(text)
        rendered = [styled_line(ui, stamp, parts[0])]
        rendered += [Text.assemble(" " * STAMP_COLUMN, ui.styled(part, style) if style
                                   else Text(part)) for part in parts[1:]]
        write(ui.render(rendered))

    return emit


def tail(locations: StatusLocations, session_id: str | None, ui: Ui,
         write: Callable[[str], None]) -> None:
    sessionlog.tail(locations, session_id, live_printer(ui, write))
