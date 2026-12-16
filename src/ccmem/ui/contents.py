"""`mem contents`: what is in memory. Memory notes by kind and age, whether each has a
current card, session summaries and their items, growth week by week, and the size on disk
of every store."""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from rich.console import RenderableType
from rich.text import Text

from ccmem import status as sidecar
from ccmem.activity import LOCAL_ZONE
from ccmem.episodes_store import session_id_of_document
from ccmem.ui.places import Places
from ccmem.ui.theme import (
    ITEM_ORDER,
    KIND_ORDER,
    Ui,
    day_label,
    item_word,
    note_kind,
    size,
)

GROWTH_WEEKS = 8
AGE_BUCKETS = ((7, "this week"), (31, "this month"), (92, "1 to 3 months"),
               (None, "older"))


@dataclass
class KindCount:
    kind: str
    count: int
    ages: dict[str, int]
    """Count per age bucket, by when the note was last written."""


@dataclass
class Cards:
    current: int
    stale: int
    missing: int


@dataclass
class Summaries:
    sessions_read: int
    sessions_summarised: int
    summaries: int
    items: dict[str, int]
    waiting: int
    waiting_running: int
    unreadable: list[str]


@dataclass
class Week:
    starts: str
    new_notes: int
    new_summaries: int
    """Sessions summarised whose first summary started in the week."""


@dataclass
class Store:
    name: str
    holds: str
    path: str
    bytes: int
    files: int
    warning: str | None = None


@dataclass
class ContentsView:
    notes: list[KindCount]
    cards: Cards
    summaries: Summaries
    growth: list[Week]
    stores: list[Store] = field(default_factory=list)

    @property
    def note_total(self) -> int:
        return sum(k.count for k in self.notes)


# --------------------------------------------------------------------------- gather


def parse_written(value: str) -> datetime | None:
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00").replace(" ", "T"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=LOCAL_ZONE)


def age_bucket(moment: datetime | None, now: datetime) -> str:
    if moment is None:
        return AGE_BUCKETS[-1][1]
    days = (now - moment).days
    for limit, label in AGE_BUCKETS:
        if limit is None or days < limit:
            return label
    return AGE_BUCKETS[-1][1]


def indexed_notes(notes_index: Path) -> list[tuple[str, str, datetime | None]]:
    """(kind, note id, when written) of each memory note in the notes index."""
    if not notes_index.is_file():
        return []
    db = sqlite3.connect(f"file:{notes_index}?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT id, kind, as_of FROM note").fetchall()
    finally:
        db.close()
    return [(note_kind(kind), note_id, parse_written(as_of)) for note_id, kind, as_of in rows
            if session_id_of_document(note_id) is None]


def summary_starts(episodes_dir: Path) -> list[datetime]:
    """When each summarised session's first summary started."""
    starts = []
    for path in episodes_dir.glob("*.json"):
        try:
            episodes = json.loads(path.read_text()).get("episodes") or []
        except (OSError, json.JSONDecodeError):
            continue
        moments = [m for m in (parse_written(e.get("started") or "") for e in episodes) if m]
        if moments:
            starts.append(min(moments))
    return starts


def week_start(moment: datetime) -> datetime:
    local = moment.astimezone(LOCAL_ZONE)
    return (local - timedelta(days=local.weekday())).replace(hour=0, minute=0, second=0,
                                                              microsecond=0)


def growth(notes: list[datetime | None], summaries: list[datetime], now: datetime
           ) -> list[Week]:
    this_week = week_start(now)
    starts = [this_week - timedelta(weeks=n) for n in reversed(range(GROWTH_WEEKS))]
    note_weeks = Counter(week_start(m) for m in notes if m)
    summary_weeks = Counter(week_start(m) for m in summaries)
    return [Week(starts=day_label(start), new_notes=note_weeks[start],
                 new_summaries=summary_weeks[start]) for start in starts]


def tree_size(path: Path, pattern: str = "**/*") -> tuple[int, int]:
    """Bytes and file count under path matching pattern; a single file counts as one."""
    if path.is_file():
        return path.stat().st_size, 1
    if not path.is_dir():
        return 0, 0
    total = files = 0
    if pattern == "**/*":
        for folder, _, names in os.walk(path):
            for name in names:
                try:
                    total += os.lstat(os.path.join(folder, name)).st_size
                    files += 1
                except OSError:
                    continue
        return total, files
    for item in path.glob(pattern):
        if item.is_file():
            total += item.stat().st_size
            files += 1
    return total, files


def gather_stores(places: Places) -> list[Store]:
    locations = places.status
    listed = [
        ("memory notes", "the notes themselves", locations.projects_root, "*/memory/*.md"),
        ("search index", "words, names and tickets of every note and summary",
         locations.notes_index, "**/*"),
        ("meaning vectors", "passages as vectors for meaning search", places.vectors, "**/*"),
        ("note cards", "the short text pasted for each memory note", locations.cards_dir,
         "**/*"),
        ("session summaries", "what each past session found and decided",
         locations.episodes_dir, "**/*"),
        ("session list", "which session read, wrote or mentioned which note",
         locations.sessions_index, "**/*"),
        ("Haiku answer cache", "every Haiku answer, so nothing is paid for twice",
         places.cache_dir, "**/*"),
        ("logs", "searches, pastes, background work, redaction", locations.state_dir,
         "*.jsonl"),
        ("hook session state", "what each session was already shown",
         locations.hook_state_dir, "**/*"),
        ("redaction backups", "transcripts as they were before scrubbing", places.backups_dir,
         "**/*"),
    ]
    stores = []
    for name, holds, path, pattern in listed:
        num_bytes, files = tree_size(path, pattern)
        warning = ("holds the original secrets in plain text" if name == "redaction backups"
                   and files else None)
        stores.append(Store(name=name, holds=holds, path=str(path), bytes=num_bytes,
                            files=files, warning=warning))
    inside_data = {Path(s.path) for s in stores}
    data_total, data_files = tree_size(places.data_dir)
    counted = [s for s in stores if Path(s.path).is_relative_to(places.data_dir)
               and Path(s.path) in inside_data]
    other_bytes = data_total - sum(s.bytes for s in counted)
    other_files = data_files - sum(s.files for s in counted)
    if other_files > 0:
        stores.append(Store(name="other files in data/", holds="experiments and old results",
                            path=str(places.data_dir), bytes=max(0, other_bytes),
                            files=other_files))
    return stores


def gather_contents(places: Places, now: datetime | None = None,
                    with_stores: bool = True) -> ContentsView:
    now = now or datetime.now(LOCAL_ZONE)
    locations = places.status
    notes = indexed_notes(locations.notes_index)
    by_kind: dict[str, list[datetime | None]] = {kind: [] for kind in KIND_ORDER}
    for kind, _, written in notes:
        by_kind[kind].append(written)
    kinds = [KindCount(kind=kind, count=len(moments),
                       ages={label: sum(1 for m in moments if age_bucket(m, now) == label)
                             for _, label in AGE_BUCKETS})
             for kind, moments in by_kind.items() if moments or kind != "other"]
    cards = sidecar.card_state(locations, [])
    running = {r["sessionId"] for r in sidecar.running_sessions(locations.claude_home)}
    names = sidecar.SessionNames(episodes_dir=locations.episodes_dir)
    summary = sidecar.summary_state(locations, [], running, names)
    starts = summary_starts(locations.episodes_dir)
    episodes = 0
    for path in locations.episodes_dir.glob("*.json"):
        try:
            episodes += len(json.loads(path.read_text()).get("episodes") or [])
        except (OSError, json.JSONDecodeError):
            continue
    return ContentsView(
        notes=kinds,
        cards=Cards(current=cards.current, stale=cards.stale, missing=cards.missing),
        summaries=Summaries(
            sessions_read=summary.sessions_summarised,
            sessions_summarised=summary.sessions_with_summaries, summaries=episodes,
            items={kind: summary.items.get(kind, 0) for kind in ITEM_ORDER}
            | {k: v for k, v in summary.items.items() if k not in ITEM_ORDER},
            waiting=summary.waiting, waiting_running=summary.waiting_running,
            unreadable=summary.unreadable),
        growth=growth([m for _, _, m in notes], starts, now),
        stores=gather_stores(places) if with_stores else [])


# --------------------------------------------------------------------------- render


def note_parts(view: ContentsView) -> list[tuple[str, int, str]]:
    labels = {"rule": "rules", "reference": "references", "state": "project state",
              "other": "other"}
    return [(labels[k.kind], k.count, k.kind) for k in view.notes]


def render_notes(view: ContentsView, ui: Ui) -> list[RenderableType]:
    out: list[RenderableType] = [ui.heading(
        f"Memory notes: {view.note_total:,}",
        "rules and references load in every session; project state is pasted when it matches")]
    out += ui.composition(note_parts(view))
    table = ui.table("kind", *(label for _, label in AGE_BUCKETS),
                     right=tuple(label for _, label in AGE_BUCKETS))
    for kind in view.notes:
        table.add_row(ui.styled(kind.kind, kind.kind),
                      *(str(kind.ages[label] or "") for _, label in AGE_BUCKETS))
    out += [Text(""), table]
    cards = view.cards
    if cards.stale or cards.missing:
        out.append(Text.assemble(
            ui.styled("cards: ", "label"), f"{cards.current:,} current, ",
            ui.styled(f"{cards.stale} changed since their card, {cards.missing} without one",
                      "warn"), ui.styled("   those paste their description; mem cards", "dim")))
    else:
        out.append(Text.assemble(ui.styled("cards: ", "label"),
                                 ui.styled("every note has a card for its current text", "good")))
    return out


def render_summaries(view: ContentsView, ui: Ui) -> list[RenderableType]:
    s = view.summaries
    out: list[RenderableType] = [ui.heading(
        f"Session summaries: {s.summaries:,}",
        f"from {s.sessions_summarised:,} of {s.sessions_read:,} sessions read "
        "(the rest were too short)")]
    parts = [(item_word(kind), count, kind) for kind, count in s.items.items()]
    out += ui.composition(parts)
    waiting = (f"{s.waiting} ended sessions waiting to be summarised"
               if s.waiting else "no ended session is waiting")
    out.append(ui.styled(f"{waiting}; {s.waiting_running} open sessions are summarised "
                         "when they end", "dim"))
    for path in s.unreadable:
        out.append(Text.assemble(ui.styled("cannot read ", "bad"), path))
    return out


def render_growth(view: ContentsView, ui: Ui) -> list[RenderableType]:
    out: list[RenderableType] = [ui.heading("Growth", "new each week, by when it was written")]
    table = ui.table("week of", "notes", "", "summaries", "", right=("notes", "summaries"))
    top = max([w.new_notes for w in view.growth] + [w.new_summaries for w in view.growth]
              + [1])
    for week in view.growth:
        table.add_row(week.starts, str(week.new_notes), ui.bar(week.new_notes, top, 16, "state"),
                      str(week.new_summaries), ui.bar(week.new_summaries, top, 16, "summary"))
    out.append(table)
    return out


def render_stores(view: ContentsView, ui: Ui) -> list[RenderableType]:
    total = sum(s.bytes for s in view.stores)
    out: list[RenderableType] = [ui.heading(f"On disk: {size(total)}")]
    table = ui.table("store", "size", "files", "", "holds", right=("size", "files"))
    top = max([s.bytes for s in view.stores] + [1])
    for store in view.stores:
        table.add_row(store.name, size(store.bytes), f"{store.files:,}",
                      ui.bar(store.bytes, top, 12, "warn" if store.warning else "search"),
                      ui.styled(store.holds, "dim"))
    out.append(table)
    for store in view.stores:
        if store.warning:
            out.append(ui.styled(f"{store.name} {store.warning.replace('holds', 'hold', 1)}: "
                                 "mem redaction", "warn"))
    return out


def render_contents(view: ContentsView, ui: Ui) -> list[RenderableType]:
    out = render_notes(view, ui) + render_summaries(view, ui) + render_growth(view, ui)
    if view.stores:
        out += render_stores(view, ui)
    return out
