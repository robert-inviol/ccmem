"""`mem background`: the work ccmem does off the hot path. Index rebuilds, card
writing, meaning vector updates, session summaries, transcript scrubbing, service restarts
and any newer job in the activity log, with runs, durations and failures."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from rich.console import RenderableType
from rich.text import Text

from ccmem.activity import LOCAL_ZONE, Activity
from ccmem.sessionlog import LogSources
from ccmem.status import parse_moment
from ccmem.ui.theme import Ui, money, plural, seconds, slowest, typical, when


@dataclass(frozen=True)
class JobKind:
    name: str
    work: Callable[[list[dict[str, Any]]], str] = lambda records: ""


def _sum(key: str, unit: str, many: str | None = None) -> Callable[[list[dict[str, Any]]], str]:
    return lambda records: plural(sum(int(r.get(key) or 0) for r in records), unit, many)


SESSION_LIST = "session list rebuilt"
JOBS = {
    (Activity.INDEX_BUILT, "notes"): JobKind(
        "notes index rebuilt",
        lambda records: f"last held {records[-1].get('memory_notes', 0):,} notes and "
                        f"{records[-1].get('summary_documents', 0):,} summary documents"),
    (Activity.INDEX_BUILT, "sessions"): JobKind(
        SESSION_LIST, lambda records: f"last held {records[-1].get('sessions', 0):,} sessions"),
    (Activity.INDEX_REFRESH_STARTED, None): JobKind("index rebuild requested"),
    (Activity.CARDS_WRITTEN, None): JobKind("note cards written", _sum("written", "card")),
    (Activity.VECTORS_BUILT, None): JobKind("meaning vectors updated",
                                            _sum("embedded", "passage")),
    (Activity.EXTRACTION, None): JobKind("sessions summarised",
                                         _sum("episodes", "summary", "summaries")),
    (Activity.OUTCOMES_JUDGED, None): JobKind("pasted memory judged",
                                              _sum("units", "pasted unit")),
    (Activity.MEMORY_CHECKED, None): JobKind(
        "notes checked for repeats",
        lambda records: f"{plural(sum(int(r.get('merged') or 0) for r in records), 'note')} "
                        f"merged away, "
                        f"{plural(sum(int(r.get('contradictions') or 0) for r in records), 'contradiction')}"),
    (Activity.RESTATEMENTS_CHECKED, None): JobKind(
        "summary items checked against notes",
        _sum("restated", "item restating a note", "items restating a note")),
    (Activity.MERGE_UNDONE, None): JobKind("merges undone", _sum("restored", "note restored",
                                                                 "notes restored")),
    (Activity.MEANING_SERVICE_STARTED, None): JobKind("meaning service started"),
    (Activity.MEANING_SERVICE_STOPPED, None): JobKind("meaning service stopped"),
}
FAILURE_OF = {Activity.INDEX_FAILED: Activity.INDEX_BUILT,
              Activity.VECTORS_FAILED: Activity.VECTORS_BUILT}
NOT_BACKGROUND = {Activity.SESSION_START, Activity.SESSION_END, Activity.NO_TRANSCRIPT}
SCRUB_JOB = "transcripts scrubbed"


@dataclass
class Job:
    name: str
    runs: int
    failures: int
    typical_seconds: float | None
    slowest_seconds: float | None
    total_seconds: float
    cost_usd: float | None
    work: str
    last: str | None


@dataclass
class Failure:
    ts: str
    job: str
    error: str


@dataclass
class BackgroundView:
    days: int
    jobs: list[Job]
    failures: list[Failure] = field(default_factory=list)


def is_failure(record: dict[str, Any]) -> bool:
    return (record.get("activity") in FAILURE_OF or record.get("status") == "failed"
            or bool(record.get("error")) or bool(record.get("failures")))


def failure_text(record: dict[str, Any]) -> str:
    if record.get("error"):
        return str(record["error"])
    if record.get("failures"):
        return "; ".join(str(f) for f in record["failures"])
    files = [f"{f.get('relative') or f.get('path')}: {f['status']}"
             for f in record.get("files", []) if str(f.get("status", "")).startswith("failed")]
    return "; ".join(files) or "failed"


def job_key(record: dict[str, Any]) -> tuple[str, str | None]:
    activity = FAILURE_OF.get(record["activity"], record["activity"])
    target = record.get("target") if activity == Activity.INDEX_BUILT else None
    return activity, target


def job_name(key: tuple[str, str | None]) -> JobKind:
    kind = JOBS.get(key)
    return kind or JobKind(key[0].replace("_", " "))


def gather_background(sources: LogSources, days: int, now: datetime | None = None
                      ) -> BackgroundView:
    since = (now or datetime.now(LOCAL_ZONE)) - timedelta(days=days)
    activity = [r for r in sources.activity if parse_moment(r["ts"]) >= since
                and r["activity"] not in NOT_BACKGROUND]
    from ccmem.activity import read_jsonl

    scrubs = [r for r in read_jsonl(sources.locations.scrub_log)
              if parse_moment(r["ts"]) >= since]
    grouped: dict[tuple[str, str | None], list[dict[str, Any]]] = defaultdict(list)
    for record in activity:
        grouped[job_key(record)].append(record)
    if scrubs:
        grouped[(SCRUB_JOB, None)] = scrubs
    jobs, failures = [], []
    for key, records in grouped.items():
        kind = JobKind(SCRUB_JOB, _sum_files) if key[0] == SCRUB_JOB else job_name(key)
        timings = [float(r["seconds"]) for r in records if isinstance(r.get("seconds"), int | float)]
        costs = [float(r["cost_usd"]) for r in records if isinstance(r.get("cost_usd"), int | float)]
        failed = [r for r in records if is_failure(r)]
        did_work = [r for r in records
                    if r.get("activity") not in FAILURE_OF and not r.get("error")]
        jobs.append(Job(
            name=kind.name, runs=len(records), failures=len(failed),
            typical_seconds=typical(timings), slowest_seconds=slowest(timings, 1.0),
            total_seconds=round(sum(timings), 1), cost_usd=round(sum(costs), 4) if costs else None,
            work=kind.work(did_work) if did_work else "",
            last=max((r["ts"] for r in records), key=parse_moment)))
        failures += [Failure(ts=r["ts"], job=kind.name, error=failure_text(r)) for r in failed]
    jobs.sort(key=lambda j: parse_moment(j.last or "1970-01-01T00:00:00+00:00"), reverse=True)
    failures.sort(key=lambda f: parse_moment(f.ts), reverse=True)
    return BackgroundView(days=days, jobs=jobs, failures=failures)


def _sum_files(records: list[dict[str, Any]]) -> str:
    changed = sum(1 for r in records for f in r.get("files", []) if f.get("status") == "redacted")
    return f"{plural(changed, 'file')} changed"


def render_background(view: BackgroundView, ui: Ui) -> list[RenderableType]:
    out: list[RenderableType] = [ui.heading(f"Background work, last {plural(view.days, 'day')}",
                                            "newest first")]
    if not view.jobs:
        return [*out, ui.styled("nothing ran in this window", "dim")]
    table = ui.table("job", "runs", "failed", "typical", "slowest", "Haiku", "did", "last",
                     right=("runs", "failed", "typical", "slowest", "Haiku"))
    for job in view.jobs:
        table.add_row(
            job.name, str(job.runs),
            ui.styled(job.failures, "bad") if job.failures else ui.styled("0", "dim"),
            seconds(job.typical_seconds), seconds(job.slowest_seconds),
            ui.styled(money(job.cost_usd), "money") if job.cost_usd else "",
            ui.styled(job.work, "dim"), ui.styled(when(job.last) if job.last else "-", "dim"))
    out.append(table)
    out.append(ui.heading("Failures", f"{len(view.failures)} in this window"))
    if not view.failures:
        out.append(ui.styled("none", "good"))
    for failure in view.failures:
        out.append(Text.assemble(ui.styled(f"{when(failure.ts):>16}  ", "dim"),
                                 ui.styled(failure.job, "bad"), f"  {failure.error}"))
    return out
