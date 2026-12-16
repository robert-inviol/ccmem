"""Plain `mem`: one screen that says whether memory is working, what is in it, how it was
used this week, what it cost, and what needs attention, each with the command that shows
more."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from ccmem.activity import LOCAL_ZONE
from ccmem.sessionlog import LogSources
from ccmem.ui import background, contents, cost, health, redaction, speed, usage
from ccmem.ui.places import Places
from ccmem.ui.theme import STYLE, Ui, millis, money, plural, size

WEEK = 7
COMMANDS = ("status", "contents", "usage", "sessions", "background", "cost", "speed",
            "redaction", "explore", "try", "help")


@dataclass
class Overview:
    now: str
    status: health.StatusView
    contents: contents.ContentsView
    usage: usage.UsageView
    hook_typical_ms: float | None
    hook_slow_ms: float | None
    spent_week_usd: float
    spent_total_usd: float
    background_runs: int
    background_failures: int
    backup_bytes: int
    problems: list[str] = field(default_factory=list)
    """What needs attention, worst first."""


def find_problems(view: Overview) -> list[str]:
    status, problems = view.status, []
    service = status.service
    missing = [h.event for h in status.hooks if not h.installed]
    if missing:
        problems.append(f"hook not installed for {', '.join(missing)}: "
                        "run scripts/install-hooks.sh")
    if not service.running:
        problems.append(f"meaning search is down ({service.error}): searches use keywords "
                        "and names only; systemctl --user start ccm.d")
    elif not service.on_gpu:
        problems.append(f"meaning search is running on the CPU ({service.device})")
    if service.last_build_error:
        problems.append(f"the last meaning vector update failed: {service.last_build_error}")
    if not status.pasting_on:
        problems.append("pasting is off (CCM_INJECT=0): searches are logged, nothing pasted")
    if status.index.out_of_date:
        problems.append("the search index is older than a note: mem index --notes")
    if view.background_failures:
        problems.append(f"{plural(view.background_failures, 'background job')} failed this "
                        "week: mem background")
    for name, line in status.error_files.items():
        problems.append(f"{name}: {line}")
    cards = view.contents.cards
    if cards.stale or cards.missing:
        problems.append(f"{cards.stale + cards.missing} notes have no card for their current "
                        "text: mem cards")
    contradictions = len(status.memory_check.contradictions)
    if contradictions:
        problems.append(f"{plural(contradictions, 'pair')} of notes contradict each other and "
                        "paste as disputed: mem dedupe --list")
    for path in view.contents.summaries.unreadable:
        problems.append(f"cannot read transcript {path}")
    restart = len(status.sessions) - status.connected
    if restart:
        problems.append(f"{plural(restart, 'open session')} started before the hook and get "
                        "no memory until restarted: mem sessions")
    if view.backup_bytes:
        problems.append(f"redaction backups hold {size(view.backup_bytes)} of original "
                        "transcripts, secrets included: mem redaction")
    return problems


def gather_overview(places: Places, sources: LogSources) -> Overview:
    now = datetime.now(LOCAL_ZONE)
    week_usage = usage.gather_usage(sources, WEEK, now)
    week_speed = speed.gather_speed(sources.recalls, WEEK, now)
    hook_times = [t for t in week_speed.by_event]
    searches = sum(t.searches for t in hook_times) or 1
    spending = cost.gather_cost(places.cache_dir, sources.activity, now, WEEK)
    jobs = background.gather_background(sources, WEEK, now)
    backups = redaction.gather_backups(places.backups_dir, sources.names)
    view = Overview(
        now=f"{now:%a} {now.day} {now:%b}, {now.hour % 12 or 12}:{now.minute:02d} "
            f"{'am' if now.hour < 12 else 'pm'}",
        status=health.gather_status(places),
        contents=contents.gather_contents(places, now, with_stores=False),
        usage=week_usage,
        hook_typical_ms=(sum((t.hook_typical or 0) * t.searches for t in hook_times) / searches
                         if hook_times else None),
        hook_slow_ms=max((t.hook_slow or 0 for t in hook_times), default=None),
        spent_week_usd=sum(d.cost_usd for d in spending.days),
        spent_total_usd=spending.total_usd,
        background_runs=sum(j.runs for j in jobs.jobs),
        background_failures=len(jobs.failures),
        backup_bytes=sum(b.bytes for b in backups))
    view.problems = find_problems(view)
    return view


# --------------------------------------------------------------------------- render


def verdict(view: Overview, ui: Ui) -> list[RenderableType]:
    status = view.status
    service = status.service
    working = status.installed and service.running and status.pasting_on
    word = "Working." if working else "Not fully working."
    dot = ("ok  " if working else "NO  ") if ui.plain else "● "
    head = Text.assemble(ui.styled(dot, "good" if working else "bad"),
                         Text(word, "" if ui.plain else "bold"))
    installed = sum(1 for h in status.hooks if h.installed)
    where = ("on the GPU" if service.on_gpu else "on the CPU") if service.running else "DOWN"
    head.append(f"  Hooks in {installed} of {len(status.hooks)} events, pasting "
                f"{'on' if status.pasting_on else 'off'}, meaning search {where}.")
    restart = len(status.sessions) - status.connected
    sessions = ui.styled(f"     {status.connected} of {len(status.sessions)} open sessions "
                         f"connected" + (f"; {restart} need a restart" if restart else ""), "dim")
    return [head, sessions]


def memory_panel(view: Overview, ui: Ui) -> list[RenderableType]:
    c = view.contents
    parts = contents.note_parts(c)
    items = sum(c.summaries.items.values())
    check = view.status.memory_check
    bold = "bold" if not ui.plain else ""
    return [ui.heading("In memory", "mem contents"), *ui.composition(parts, 44),
            Text.assemble(ui.styled(f"{c.summaries.summaries:,} ", bold),
                          "session summaries with ",
                          ui.styled(f"{items:,}", bold), " items"),
            Text.assemble(ui.styled(f"{check.notes_merged:,} ", bold),
                          "repeated notes merged away, ",
                          ui.styled(f"{len(check.contradictions):,}", bold),
                          " contradictions open")]


def usage_panel(view: Overview, ui: Ui) -> list[RenderableType]:
    u = view.usage
    grid = ui.grid()
    grid.add_row("searches", Text.assemble(ui.spark([d.searches for d in u.per_day]),
                                           f"  {u.searches:,}"))
    grid.add_row("pasted", Text.assemble(ui.spark([d.pastes for d in u.per_day], "paste"),
                                         f"  {u.pastes:,} into {plural(len([s for s in u.sessions if s.pastes]), 'session')}"))
    if u.outcomes is not None:
        grid.add_row("helped", ", ".join(f"{n} {o}" for o, n in u.outcomes.items()))
    grid.add_row("hook time", f"{millis(view.hook_typical_ms)} typical, "
                 f"{millis(view.hook_slow_ms)} for the slowest 5%")
    grid.add_row("Haiku", Text.assemble(ui.styled(money(view.spent_week_usd), "money"),
                                        f" this week, {money(view.spent_total_usd)} in all"))
    grid.add_row("background", f"{plural(view.background_runs, 'job')}, "
                 f"{view.background_failures} failed")
    days = view.usage.per_day
    span = f"{days[0].day} to {days[-1].day}" if days else ""
    return [ui.heading(f"Last {WEEK} days", span), grid]


def render_overview(view: Overview, ui: Ui) -> list[RenderableType]:
    title = Text.assemble(ui.styled("ccmem", "title"), ui.styled("  memory for Claude Code", "dim"))
    title.append(f"   {view.now}", "" if ui.plain else STYLE["dim"])
    out: list[RenderableType] = [title, Text(""), *verdict(view, ui)]
    left, right = memory_panel(view, ui), usage_panel(view, ui)
    if ui.plain or ui.width < 110:
        out += left + right
    else:
        columns = Table.grid(padding=(0, 6))
        columns.add_column(width=58)
        columns.add_column()
        columns.add_row(Group(*left), Group(*right))
        out.append(columns)
    out.append(ui.heading("Needs attention" if view.problems else "Nothing needs attention"))
    for problem in view.problems:
        out.append(Text.assemble(ui.styled("  ! " if ui.plain else "  ▲ ", "warn"), problem))
    hint = Text("\n")
    for position, command in enumerate(COMMANDS):
        hint.append("mem " if position == 0 else "  ", "" if ui.plain else STYLE["dim"])
        hint.append(command, "" if ui.plain else "#5fa8d3")
    out.append(hint)
    return out
