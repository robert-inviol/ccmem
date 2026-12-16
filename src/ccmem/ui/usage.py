"""`mem usage`: how memory is being used. Searches and pastes day by day, what started
them, which sessions got the most, the most pasted memories and, where recorded, whether a
pasted memory was used, ignored or contradicted, which memories are disputed, the
reminders given before actions that are hard to take back, and how many of the user's
corrections each week repeat one he gave in an earlier session."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from rich.console import RenderableType
from rich.text import Text

from ccmem import repeats as repeat_counts
from ccmem.activity import LOCAL_ZONE, Activity
from ccmem.episodes_store import session_id_of_document
from ccmem.sessionlog import LogSources
from ccmem.status import parse_moment
from ccmem.ui import outcomes
from ccmem.ui.documents import describe
from ccmem.ui.theme import Ui, day_label, plural, when
from ccmem.vocabulary import LOCAL

TOP_ROWS = 10


@dataclass
class Day:
    day: str
    searches: int
    pastes: int
    """Memories pasted."""
    sessions: int


@dataclass
class Trigger:
    trigger: str
    searches: int
    pastes: int


@dataclass
class MemoryUse:
    document_id: str
    title: str
    kind: str
    pasted: int
    sessions: int
    last: str
    used: int
    ignored: int
    contradicted: int
    disputed: int


@dataclass
class SessionUse:
    session_id: str
    name: str
    searches: int
    pastes: int
    last: str


@dataclass
class Reminders:
    action: str
    shown: int
    not_asked: int
    """Shown when the user's latest message did not ask for the action."""


@dataclass
class UsageView:
    days: int
    per_day: list[Day]
    triggers: list[Trigger]
    memories: list[MemoryUse]
    """Every memory pasted in the window, most pasted first."""
    sessions: list[SessionUse]
    outcomes: dict[str, int] | None
    """Count per outcome; None when no outcome was recorded in the window."""
    disputed: list[MemoryUse]
    held_back: int
    """Strong matches not pasted because the session had already been shown them."""
    reminders: list[Reminders]
    repeats: list[repeat_counts.WeekCount]
    """Corrections and repeated corrections per week; [] before the first count."""

    @property
    def searches(self) -> int:
        return sum(d.searches for d in self.per_day)

    @property
    def pastes(self) -> int:
        return sum(d.pastes for d in self.per_day)


def local_day(ts: str) -> datetime:
    return parse_moment(ts).astimezone(LOCAL_ZONE).replace(hour=0, minute=0, second=0,
                                                           microsecond=0)


def memory_key(document_id: str) -> str:
    """One key per memory: a memory note's id, or for a session summary the summary it
    belongs to, so the documents of one summary count together."""
    session_id = session_id_of_document(document_id)
    if session_id is None:
        return document_id
    segment_part = document_id.rsplit("/", 1)[-1].rsplit("-", 1)[0]
    return f"episodes/{session_id}/{segment_part}"


def trigger_kind(record: dict[str, Any]) -> str:
    if record.get("event") == "UserPromptSubmit":
        return "typed prompt"
    return "subagent tool call" if record.get("agent_id") else "tool call"


def gather_usage(sources: LogSources, days: int, now: datetime | None = None) -> UsageView:
    now = now or datetime.now(LOCAL_ZONE)
    first_day = local_day(now.isoformat()) - timedelta(days=days - 1)
    recalls = [r for r in sources.recalls if local_day(r["ts"]) >= first_day]
    activity = [r for r in sources.activity if local_day(r["ts"]) >= first_day]

    by_day: dict[datetime, list[dict[str, Any]]] = defaultdict(list)
    for record in recalls:
        by_day[local_day(record["ts"])].append(record)
    per_day = []
    for offset in range(days):
        moment = first_day + timedelta(days=offset)
        records = by_day.get(moment, [])
        per_day.append(Day(day=day_label(moment), searches=len(records),
                           pastes=sum(len(r.get("injected") or []) for r in records),
                           sessions=len({r["session_id"] for r in records})))

    trigger_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in recalls:
        counts = trigger_counts[trigger_kind(record)]
        counts[0] += 1
        counts[1] += len(record.get("injected") or [])
    triggers = [Trigger(trigger=k, searches=v[0], pastes=v[1])
                for k, v in sorted(trigger_counts.items(), key=lambda kv: -kv[1][0])]

    judged = outcomes.judgements(recalls + activity)
    disputes = outcomes.disputes(recalls + activity)
    named = {d for r in recalls for d in r.get("injected") or []}
    named |= {j.document_id for j in judged} | {d.document_id for d in disputes}
    info = describe(sources.locations.notes_index, named)
    memory_of = {d: memory_key(d) for d in named}
    pasted: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in recalls:
        for document_id in record.get("injected") or []:
            pasted[memory_of[document_id]].append(record)
    involved = set(pasted) | {memory_of[j.document_id] for j in judged} | {
        memory_of[d.document_id] for d in disputes}
    info |= {memory_of[d]: info[d] for d in named}
    outcome_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for judgement in judged:
        outcome_counts[memory_of[judgement.document_id]][judgement.outcome] += 1
    disputed_counts = Counter(memory_of[d.document_id] for d in disputes)

    def use(document_id: str) -> MemoryUse:
        records = pasted.get(document_id, [])
        counts = outcome_counts[document_id]
        moments = [r["ts"] for r in records] + [j.ts for j in judged
                                                 if memory_of[j.document_id] == document_id]
        return MemoryUse(
            document_id=document_id, title=info[document_id].title, kind=info[document_id].kind,
            pasted=len(records), sessions=len({r["session_id"] for r in records}),
            last=max(moments, key=lambda ts: parse_moment(ts)) if moments else "",
            used=counts["used"], ignored=counts["ignored"],
            contradicted=counts["contradicted"], disputed=disputed_counts[document_id])

    memories = sorted((use(d) for d in involved), key=lambda m: (-m.pasted, m.title))
    session_counts: dict[str, list[Any]] = {}
    for record in recalls:
        row = session_counts.setdefault(record["session_id"], [0, 0, record["ts"]])
        row[0] += 1
        row[1] += len(record.get("injected") or [])
        row[2] = record["ts"]
    sessions = sorted(
        (SessionUse(session_id=sid, name=sources.name_of(sid) or sid[:8], searches=s, pastes=p,
                    last=last) for sid, (s, p, last) in session_counts.items()),
        key=lambda s: (-s.pastes, -s.searches))
    total = Counter(j.outcome for j in judged)
    held_back = sum(1 for r in recalls if not r.get("injected") and "injected" in r
                    and any(h.get("passes_gate") for h in r.get("hits", [])))
    reminder_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in activity:
        if record.get("activity") == Activity.REMINDER_SHOWN:
            counts = reminder_counts[str(record.get("action", "")).lower()]
            counts[0] += 1
            counts[1] += not record.get("asked")
    reminders = [Reminders(action=a, shown=c[0], not_asked=c[1])
                 for a, c in sorted(reminder_counts.items(), key=lambda kv: -kv[1][0])]
    return UsageView(
        days=days, per_day=per_day, triggers=triggers, memories=memories, sessions=sessions,
        outcomes={o: total[o] for o in outcomes.OUTCOMES} if judged else None,
        disputed=[m for m in memories if m.disputed], held_back=held_back,
        reminders=reminders,
        repeats=repeat_counts.weekly_counts(sources.locations.repeats,
                                            today=now.date()))


# --------------------------------------------------------------------------- render


def outcome_cells(ui: Ui, memory: MemoryUse, recorded: bool) -> list[Text]:
    if not recorded:
        return []
    return [ui.styled(memory.used, "used"), ui.styled(memory.ignored, "ignored"),
            ui.styled(memory.contradicted, "contradicted")]


def memory_table(ui: Ui, memories: list[MemoryUse], recorded: bool) -> RenderableType:
    headers = ["memory", "pasted", "sessions"] + (["used", "ignored", "contradicted"]
                                                  if recorded else []) + ["last"]
    table = ui.table(*headers, right=("pasted", "sessions", "used", "ignored", "contradicted"))
    for memory in memories:
        title = ui.styled(memory.title, memory.kind)
        if memory.disputed:
            title.append(" (disputed)", "" if ui.plain else "#f2c14e")
        table.add_row(title, str(memory.pasted), str(memory.sessions),
                      *outcome_cells(ui, memory, recorded),
                      ui.styled(when(memory.last) if memory.last else "-", "dim"))
    return table


def render_usage(view: UsageView, ui: Ui) -> list[RenderableType]:
    given = sum(1 for s in view.sessions if s.pastes)
    out: list[RenderableType] = [ui.heading(
        f"Last {plural(view.days, 'day')}",
        f"{view.searches:,} searches in {plural(len(view.sessions), 'session')}; "
        f"{plural(view.pastes, 'memory', 'memories')} pasted into {plural(given, 'session')}")]
    table = ui.table("day", "searches", "", "pasted", "", "sessions",
                     right=("searches", "pasted", "sessions"))
    top_search = max([d.searches for d in view.per_day] + [1])
    top_paste = max([d.pastes for d in view.per_day] + [1])
    for day in view.per_day:
        table.add_row(day.day, str(day.searches), ui.bar(day.searches, top_search, 14),
                      str(day.pastes), ui.bar(day.pastes, top_paste, 8, "paste"),
                      str(day.sessions))
    out.append(table)
    if view.held_back:
        out.append(ui.styled(f"{plural(view.held_back, 'strong match', 'strong matches')} "
                             "held back because the session had already been shown them", "dim"))

    out.append(ui.heading("What started the searches"))
    triggers = ui.table("after", "searches", "pasted", right=("searches", "pasted"))
    for trigger in view.triggers:
        triggers.add_row(trigger.trigger, f"{trigger.searches:,}", str(trigger.pastes))
    out.append(triggers)

    out.append(ui.heading(f"Corrections {LOCAL.reader} repeated", "one already given in an earlier session"))
    if view.repeats:
        table = ui.table("week of", "corrections", "repeated", "",
                         right=("corrections", "repeated"))
        top = max([w.repeats for w in view.repeats] + [1])
        for week in view.repeats:
            table.add_row(day_label(datetime(week.week_start.year, week.week_start.month,
                                             week.week_start.day, tzinfo=LOCAL_ZONE)),
                          str(week.corrections), str(week.repeats),
                          ui.bar(week.repeats, top, 10))
        out.append(table)
    else:
        out.append(ui.styled("not counted yet: the ccm-repeats timer counts once a day", "dim"))
    out.append(ui.heading("Reminders before a commit, push, merge or post",
                          f"{LOCAL.reader_possessive} words and rules, pasted before the command ran"))
    if view.reminders:
        table = ui.table("before", "shown", "not asked for", right=("shown", "not asked for"))
        for reminder in view.reminders:
            table.add_row(reminder.action, str(reminder.shown), str(reminder.not_asked))
        out.append(table)
    else:
        out.append(ui.styled("none in this window", "dim"))

    out.append(ui.heading("Did the pasted memories help?"))
    if view.outcomes is None:
        out.append(ui.styled(f"{outcomes.NOT_RECORDED}: no usefulness outcome was logged in "
                             "this window", "dim"))
    else:
        parts = [(name, view.outcomes[name], name) for name in outcomes.OUTCOMES]
        out += ui.composition(parts, 40)
    recorded = view.outcomes is not None
    out.append(ui.heading("Most pasted", "mem explore browses each paste"))
    pasted = [m for m in view.memories if m.pasted][:TOP_ROWS]
    out.append(memory_table(ui, pasted, recorded) if pasted
               else ui.styled("nothing was pasted in this window", "dim"))
    if recorded:
        ignored = sorted((m for m in view.memories if m.ignored or m.contradicted),
                         key=lambda m: (-(m.ignored + m.contradicted), m.title))[:TOP_ROWS]
        out.append(ui.heading("Most ignored or contradicted"))
        out.append(memory_table(ui, ignored, recorded) if ignored
                   else ui.styled("none", "dim"))
    out.append(ui.heading("Disputed memories", "another session said the memory is wrong"))
    out.append(memory_table(ui, view.disputed, recorded) if view.disputed
               else ui.styled("none recorded", "dim"))

    out.append(ui.heading("Sessions", "mem session <name> shows one"))
    table = ui.table("session", "searches", "pasted", "last search",
                     right=("searches", "pasted"))
    for session in view.sessions[:TOP_ROWS]:
        table.add_row(session.name, f"{session.searches:,}", str(session.pastes),
                      ui.styled(when(session.last), "dim"))
    out.append(table if view.sessions else ui.styled("no searches in this window", "dim"))
    return out
