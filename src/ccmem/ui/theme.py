"""The console, the colours and the small formatting pieces every view shares.

Colour is on when the output is a terminal and NO_COLOR is unset. Otherwise output is plain
text: no colour codes, tables without borders, numbers instead of sparklines, so it pipes
and greps cleanly.
"""

from __future__ import annotations

import io
import os
import shutil
import statistics
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import IO

from rich import box
from rich.console import Console, RenderableType
from rich.table import Table
from rich.text import Text

from ccmem.activity import LOCAL_ZONE
from ccmem.sessionlog import when

__all__ = ["when"]

PLAIN_WIDTH = 100
SPARK_BLOCKS = "▁▂▃▄▅▆▇█"

STYLE = {
    "title": "bold #f3ead8",
    "dim": "#8a8f98",
    "label": "#b9bec7",
    "good": "#4fd18b",
    "warn": "#f2c14e",
    "bad": "bold #ff6b6b",
    "rule": "#e8a33d",
    "reference": "#5fa8d3",
    "state": "#8fbf7f",
    "other": "#8a8f98",
    "summary": "#c18fd6",
    "paste": "bold #4fd18b",
    "search": "#5fa8d3",
    "fact": "#9ab8d6",
    "decision": "#e8a33d",
    "correction": "#ff8c69",
    "dead_end": "#8a8f98",
    "open_thread": "#c18fd6",
    "used": "#4fd18b",
    "ignored": "#8a8f98",
    "contradicted": "bold #ff6b6b",
    "disputed": "#f2c14e",
    "money": "#e8c07d",
}
"""Style per meaning. A memory kind, a summary item kind and a usefulness outcome each keep
one colour in every view."""

NOTE_KINDS = {"feedback": "rule", "user": "reference", "reference": "reference",
              "project": "state"}
"""Note type in a note's frontmatter to the plain word the views use."""

KIND_ORDER = ("rule", "reference", "state", "other")
ITEM_ORDER = ("fact", "decision", "correction", "dead_end", "open_thread")


def note_kind(frontmatter_type: str) -> str:
    return NOTE_KINDS.get(frontmatter_type, "other")


def item_word(kind: str) -> str:
    return kind.replace("_", " ")


@dataclass
class Ui:
    """Where output goes and whether it is coloured."""

    plain: bool
    width: int
    terminal: bool = False
    """Output goes to a terminal, so live lines are fitted to its width."""

    @classmethod
    def for_stream(cls, stream: IO[str] | None = None, color: bool | None = None) -> Ui:
        stream = stream or sys.stdout
        is_tty = hasattr(stream, "isatty") and stream.isatty()
        if color is None:
            color = is_tty and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        width = (shutil.get_terminal_size((PLAIN_WIDTH, 40)).columns if is_tty
                 else int(os.environ.get("COLUMNS") or PLAIN_WIDTH))
        return cls(plain=not color, width=width, terminal=is_tty)

    def console(self, file: IO[str]) -> Console:
        return Console(file=file, width=self.width, force_terminal=not self.plain,
                       color_system=None if self.plain else "truecolor", no_color=self.plain,
                       highlight=False, emoji=False, markup=False, soft_wrap=True,
                       legacy_windows=False)

    def render(self, renderables: Iterable[RenderableType]) -> str:
        """The renderables drawn one after another, as text (with colour codes when on)."""
        buffer = io.StringIO()
        console = self.console(buffer)
        for renderable in renderables:
            console.print(renderable)
        return "\n".join(line.rstrip() for line in buffer.getvalue().rstrip("\n").splitlines())

    def table(self, *headers: str, right: Sequence[str] = ()) -> Table:
        """A table with a header row; columns named in `right` are right aligned."""
        table = Table(box=None if self.plain else box.SIMPLE_HEAD, show_edge=False,
                      pad_edge=False, header_style="" if self.plain else STYLE["label"],
                      padding=(0, 2, 0, 0) if self.plain else (0, 1))
        for header in headers:
            table.add_column(header, justify="right" if header in right else "left",
                             overflow="fold")
        return table

    def grid(self) -> Table:
        """Two columns without a header: a dim label and its value."""
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="" if self.plain else STYLE["label"], no_wrap=True)
        grid.add_column(overflow="fold")
        return grid

    def heading(self, title: str, hint: str | None = None) -> Text:
        """A section title after a blank line, with a dim hint such as the command that
        shows more."""
        text = Text()
        text.append(title, "" if self.plain else STYLE["title"])
        if hint:
            text.append(f"   {hint}", "" if self.plain else STYLE["dim"])
        return Text("\n").append_text(text)

    def styled(self, value: object, style: str) -> Text:
        return Text(str(value), "" if self.plain else STYLE.get(style, style))

    def spark(self, values: Sequence[float], style: str = "search") -> Text:
        """A sparkline; plain output lists the numbers."""
        if self.plain:
            return Text(" ".join(f"{v:g}" for v in values))
        top = max(values, default=0) or 1
        blocks = "".join(" " if v == 0 else SPARK_BLOCKS[min(7, int(v / top * 7.999))]
                         for v in values)
        return Text(blocks, STYLE.get(style, style))

    def bar(self, value: float, top: float, cells: int = 24, style: str = "search") -> Text:
        """A horizontal bar of value against top."""
        filled = round(cells * value / top) if top else 0
        if value and not filled:
            filled = 1
        if self.plain:
            return Text("#" * filled)
        return Text("━" * filled, STYLE.get(style, style)).append("╌" * (cells - filled),
                                                                 "#3a3f47")

    def composition(self, parts: Sequence[tuple[str, int, str]], cells: int = 60
                    ) -> list[RenderableType]:
        """A bar split by share with its legend; plain output gives the legend alone."""
        if self.plain or not sum(count for _, count, _ in parts):
            return [self.legend(parts)]
        return [self.strata(parts, cells), self.legend(parts)]

    def strata(self, parts: Sequence[tuple[str, int, str]], cells: int = 60) -> Text:
        """One bar split by share, a cell colour per part."""
        total = sum(count for _, count, _ in parts)
        text = Text()
        used = 0
        for position, (_, count, style) in enumerate(parts):
            share = (cells - used if position == len(parts) - 1
                     else max(1 if count else 0, round(cells * count / total)))
            used += share
            text.append("█" * share, STYLE.get(style, style))
        return text

    def legend(self, parts: Sequence[tuple[str, int, str]]) -> Text:
        text = Text()
        for position, (label, count, style) in enumerate(parts):
            if position:
                text.append("  ")
            if not self.plain:
                text.append("■ ", STYLE.get(style, style))
            text.append(f"{count:,} ", "" if self.plain else "bold")
            text.append(label)
        return text


# --------------------------------------------------------------------------- numbers


def plural(count: int, word: str, many: str | None = None) -> str:
    return f"{count:,} {word if count == 1 else many or word + 's'}"


def size(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "-"
    value = float(num_bytes)
    for unit in ("bytes", "KB", "MB", "GB"):
        if value < 1000 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "bytes" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} GB"


def money(usd: float | None) -> str:
    if usd is None:
        return "not recorded"
    return f"${usd:,.2f}" if usd >= 0.995 or usd == 0 else f"${usd:.3f}"


def millis(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f} ms" if value >= 10 else f"{value:.1f} ms"


def seconds(value: float | None) -> str:
    if value is None:
        return "-"
    if value < 60:
        return f"{value:.1f} s"
    return f"{value / 60:.1f} min"


def typical(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def slowest(values: Sequence[float], share: float = 0.95) -> float | None:
    """The value below which `share` of values fall."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * share))]


def age(moment: datetime, now: datetime | None = None) -> str:
    """Like "3 days ago", "5 hours ago", "just now"."""
    elapsed = ((now or datetime.now(LOCAL_ZONE)) - moment).total_seconds()
    for unit, length in (("day", 86400), ("hour", 3600), ("minute", 60)):
        if elapsed >= length:
            return f"{plural(int(elapsed // length), unit)} ago"
    return "just now"


def day_label(moment: datetime) -> str:
    """Like "Sat 28 Nov"."""
    local = moment.astimezone(LOCAL_ZONE)
    return f"{local:%a} {local.day} {local:%b}"
