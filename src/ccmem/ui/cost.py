"""`mem cost`: what ccmem has spent on Haiku. Every paid call leaves one answer in
the cache (data/cache/<purpose>/), with its cost and token counts, dated by when it was
written; reruns read the cache instead of paying again. Cache reuse per run comes from the
activity log where a job records it."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from rich.console import RenderableType
from rich.text import Text

from ccmem.activity import LOCAL_ZONE
from ccmem.status import parse_moment
from ccmem.ui.theme import Ui, day_label, money, plural

PURPOSES = {
    "episodes": "session summaries",
    "cards": "note cards",
    "dedupe_check": "repeat and contradiction checks",
    "dedupe_merge": "merged notes written",
    "dedupe_hook": "merged notes' index lines",
    "usefulness": "usefulness judgements",
    "summaries": "note summaries (experiment)",
    "llm_select": "evaluation experiments",
    "paraphrase": "evaluation experiments",
    "same_rule": "evaluation experiments",
}
"""Cache folder to what the calls in it were for; another folder is shown by its name."""
COST_DAYS = 14


@dataclass
class Purpose:
    purpose: str
    calls: int
    cost_usd: float
    input_tokens: int
    """Input tokens including cache writes and cache reads."""
    cached_input_tokens: int
    """Input tokens read from Anthropic's prompt cache, billed at a tenth."""
    output_tokens: int
    first: str | None
    last: str | None


@dataclass
class CostDay:
    day: str
    cost_usd: float
    calls: int
    by_purpose: dict[str, float]


@dataclass
class Reuse:
    job: str
    calls: int
    """Haiku calls the runs paid for."""
    reused: int
    """Answers read from the local cache instead."""


@dataclass
class CostView:
    purposes: list[Purpose]
    days: list[CostDay]
    reuse: list[Reuse]

    @property
    def total_usd(self) -> float:
        return sum(p.cost_usd for p in self.purposes)

    @property
    def calls(self) -> int:
        return sum(p.calls for p in self.purposes)


def purpose_of(folder: str) -> str:
    return PURPOSES.get(folder, folder.replace("_", " "))


def cached_calls(cache_dir: Path) -> list[tuple[str, datetime, dict[str, Any]]]:
    """(purpose, written, answer) of every cached Haiku answer."""
    found = []
    if not cache_dir.is_dir():
        return found
    for folder in sorted(p for p in cache_dir.iterdir() if p.is_dir()):
        for path in folder.glob("*.json"):
            try:
                answer = json.loads(path.read_text())
                written = datetime.fromtimestamp(path.stat().st_mtime, LOCAL_ZONE)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(answer, dict):
                found.append((purpose_of(folder.name), written, answer))
    return found


def gather_cost(cache_dir: Path, activity: list[dict[str, Any]], now: datetime | None = None,
                days: int = COST_DAYS) -> CostView:
    now = now or datetime.now(LOCAL_ZONE)
    totals: dict[str, Purpose] = {}
    per_day: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    calls_per_day: dict[str, int] = defaultdict(int)
    first_day = (now - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0,
                                                         microsecond=0)
    for purpose, written, answer in cached_calls(cache_dir):
        usage = answer.get("usage") or {}
        cost = float(answer.get("total_cost_usd") or 0.0)
        row = totals.setdefault(purpose, Purpose(purpose, 0, 0.0, 0, 0, 0, None, None))
        row.calls += 1
        row.cost_usd += cost
        cached = int(usage.get("cache_read_input_tokens") or 0)
        row.input_tokens += (int(usage.get("input_tokens") or 0) + cached
                             + int(usage.get("cache_creation_input_tokens") or 0))
        row.cached_input_tokens += cached
        row.output_tokens += int(usage.get("output_tokens") or 0)
        stamp = written.isoformat(timespec="seconds")
        row.first = min(row.first or stamp, stamp)
        row.last = max(row.last or stamp, stamp)
        if written >= first_day:
            label = day_label(written)
            per_day[label][purpose] += cost
            calls_per_day[label] += 1
    cost_days = []
    for offset in range(days):
        label = day_label(first_day + timedelta(days=offset))
        spent = per_day.get(label, {})
        cost_days.append(CostDay(day=label, cost_usd=round(sum(spent.values()), 4),
                                 calls=calls_per_day.get(label, 0),
                                 by_purpose={k: round(v, 4) for k, v in spent.items()}))
    reuse: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in activity:
        if isinstance(record.get("cached"), int) and isinstance(record.get("calls"), int):
            row = reuse[record["activity"].replace("_", " ")]
            row[0] += record["calls"]
            row[1] += record["cached"]
    return CostView(
        purposes=sorted(totals.values(), key=lambda p: -p.cost_usd), days=cost_days,
        reuse=[Reuse(job=k, calls=v[0], reused=v[1]) for k, v in reuse.items()])


def tokens(count: int) -> str:
    return f"{count / 1_000_000:.1f} M" if count >= 1_000_000 else f"{count / 1000:.0f} k"


def render_cost(view: CostView, ui: Ui) -> list[RenderableType]:
    out: list[RenderableType] = [ui.heading(
        f"Haiku spend: {money(view.total_usd)} in total",
        f"{view.calls:,} paid calls; reruns read the cache and cost nothing")]
    table = ui.table("for", "calls", "spent", "input", "of it cached", "output", "since",
                     right=("calls", "spent", "input", "of it cached", "output"))
    for purpose in view.purposes:
        table.add_row(purpose.purpose, f"{purpose.calls:,}",
                      ui.styled(money(purpose.cost_usd), "money"), tokens(purpose.input_tokens),
                      tokens(purpose.cached_input_tokens), tokens(purpose.output_tokens),
                      ui.styled(day_label(parse_moment(purpose.first)) if purpose.first else "-",
                                "dim"))
    out.append(table if view.purposes else ui.styled("no Haiku calls yet", "dim"))

    window = sum(d.cost_usd for d in view.days)
    out.append(ui.heading(f"Last {len(view.days)} days: {money(window)}"))
    days = ui.table("day", "spent", "", "calls", "on", right=("spent", "calls"))
    top = max([d.cost_usd for d in view.days] + [0.0001])
    for day in view.days:
        on = ", ".join(f"{name} {money(cost)}" for name, cost in
                       sorted(day.by_purpose.items(), key=lambda kv: -kv[1]))
        days.add_row(day.day, money(day.cost_usd) if day.calls else ui.styled("-", "dim"),
                     ui.bar(day.cost_usd, top, 20, "money"), str(day.calls or ""),
                     ui.styled(on, "dim"))
    out.append(days)
    out.append(ui.heading("Answers reused from the cache", "as the jobs logged it"))
    if not view.reuse:
        out.append(ui.styled("not recorded", "dim"))
    for row in view.reuse:
        out.append(Text(f"{row.job}: {plural(row.calls, 'paid call')}, "
                        f"{row.reused:,} answered from the cache"))
    return out
