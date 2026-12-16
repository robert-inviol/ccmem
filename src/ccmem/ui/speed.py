"""`mem speed`: how long the hook makes Claude Code wait. Hook time per event, split into
the meaning search and the rest (keyword and name lookup, building the paste), typical and
slowest, day by day."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from rich.console import RenderableType

from ccmem.activity import LOCAL_ZONE
from ccmem.status import meaning_was_down, parse_moment
from ccmem.ui.theme import Ui, day_label, millis, plural, slowest, typical

EVENT_WORDS = {"UserPromptSubmit": "after a prompt", "PostToolUse": "after a tool call"}


@dataclass
class Timing:
    label: str
    searches: int
    hook_typical: float | None
    hook_slow: float | None
    """95 in 100 searches are faster than this."""
    meaning_typical: float | None
    """Meaning-search round trips that asked the service (not reused from the prompt)."""
    lookup_typical: float | None
    """Hook time less the meaning search, over searches logged with their meaning search."""


@dataclass
class SpeedView:
    days: int
    by_event: list[Timing]
    by_day: list[Timing]
    meaning_down: int
    left_out: int
    """Searches logged before meaning search existed, left out of the per-event table so
    its columns describe the same searches."""


def timing(label: str, records: list[dict[str, Any]]) -> Timing:
    hook = [float(r["latency_ms"]) for r in records if "latency_ms" in r]
    asked = [r for r in records if (r.get("meaning") or {}).get("status") == "ok"
             and not r["meaning"].get("cached") and "ms" in r["meaning"]]
    meaning = [float(r["meaning"]["ms"]) for r in asked]
    lookup = [float(r["latency_ms"]) - float(r["meaning"].get("ms") or 0.0)
              for r in records if "latency_ms" in r and isinstance(r.get("meaning"), dict)]
    return Timing(label=label, searches=len(records), hook_typical=typical(hook),
                  hook_slow=slowest(hook), meaning_typical=typical(meaning),
                  lookup_typical=typical(lookup))


def gather_speed(recalls: list[dict[str, Any]], days: int, now: datetime | None = None
                 ) -> SpeedView:
    now = now or datetime.now(LOCAL_ZONE)
    first_day = (now - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0,
                                                         microsecond=0)
    window = [r for r in recalls if parse_moment(r["ts"]) >= first_day]
    current = [r for r in window if isinstance(r.get("meaning"), dict)] or window
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in current:
        by_event[EVENT_WORDS.get(record.get("event", ""), record.get("event", "other"))].append(
            record)
    for record in window:
        by_day[day_label(parse_moment(record["ts"]))].append(record)
    days_list = [day_label(first_day + timedelta(days=n)) for n in range(days)]
    return SpeedView(
        days=days,
        by_event=[timing(label, records) for label, records in sorted(by_event.items())],
        by_day=[timing(day, by_day.get(day, [])) for day in days_list],
        meaning_down=sum(1 for r in window if meaning_was_down(r)),
        left_out=len(window) - len(current))


def timing_row(timing: Timing) -> list[str]:
    return [timing.label, f"{timing.searches:,}", millis(timing.hook_typical),
            millis(timing.hook_slow), millis(timing.meaning_typical),
            millis(timing.lookup_typical)]


HEADERS = ("searches", "typical", "slowest 5%", "meaning search", "rest")


def render_speed(view: SpeedView, ui: Ui) -> list[RenderableType]:
    out: list[RenderableType] = [ui.heading(
        f"Hook time, last {plural(view.days, 'day')}",
        "how long Claude Code waits for memory on each event")]
    table = ui.table("event", *HEADERS, right=HEADERS)
    for row in view.by_event:
        table.add_row(*timing_row(row))
    out.append(table if view.by_event else ui.styled("no searches in this window", "dim"))
    out.append(ui.styled("meaning search: the round trip to the service, when it was asked; "
                         "rest: keyword and name lookup and building the paste", "dim"))
    if view.left_out:
        out.append(ui.styled(f"{plural(view.left_out, 'earlier search', 'earlier searches')} "
                             "logged before meaning search existed are left out above", "dim"))
    if view.meaning_down:
        out.append(ui.styled(f"{plural(view.meaning_down, 'search', 'searches')} ran without "
                             "meaning search because the service did not answer", "warn"))
    out.append(ui.heading("Day by day"))
    table = ui.table("day", *HEADERS, "", right=HEADERS)
    top = max([d.hook_typical or 0 for d in view.by_day] + [1])
    for row in view.by_day:
        table.add_row(*timing_row(row), ui.bar(row.hook_typical or 0, top, 16))
    out.append(table)
    return out
