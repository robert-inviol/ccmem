"""`mem redaction`: what transcript scrubbing changed. Runs at session end, the last bulk
run, counts by kind of secret from the last bulk scan, and the backups of the original
files. Never shows a secret value or any part of one."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import RenderableType
from rich.text import Text

from ccmem.activity import read_jsonl
from ccmem.status import SessionNames, parse_moment, running_sessions
from ccmem.ui.contents import tree_size
from ccmem.ui.places import Places
from ccmem.ui.theme import Ui, plural, size, when

RECENT_RUNS = 12
_STAMP = re.compile(r"^(\d{8}T\d{6}Z)(?:-session-end-([0-9a-f-]+))?")


@dataclass
class SessionEndRuns:
    runs: int
    by_status: dict[str, int]
    files_changed: int
    files_unchanged: int
    files_failed: int
    secrets_replaced: int
    lines_changed: int
    left_behind: int
    """Secrets found again after scrubbing, outside thinking blocks."""


@dataclass
class Run:
    ts: str
    session: str
    status: str
    files: int
    files_changed: int
    secrets_replaced: int
    failed: list[str]


@dataclass
class BulkRun:
    backup_dir: str | None
    files: dict[str, int]
    secrets_replaced: int
    lines_changed: int
    left_behind: int


@dataclass
class SecretKind:
    kind: str
    tier: str
    found: int
    files: int


@dataclass
class BulkScan:
    scanned: str
    """When the findings file was written."""
    findings: int
    files: int
    in_running_sessions: int
    kinds: list[SecretKind]


@dataclass
class Backup:
    folder: str
    made: str | None
    reason: str
    bytes: int
    files: int


@dataclass
class RedactionView:
    session_end: SessionEndRuns
    recent: list[Run]
    bulk_run: BulkRun | None
    bulk_scan: BulkScan | None
    backups: list[Backup]

    @property
    def backup_bytes(self) -> int:
        return sum(b.bytes for b in self.backups)


def read_concatenated_json(path: Path) -> list[dict[str, Any]]:
    """Every JSON object in a file of objects written one after another, pretty or not."""
    if not path.is_file():
        return []
    text = path.read_text()
    decoder = json.JSONDecoder()
    found, position = [], 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            return found
        try:
            value, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            next_line = text.find("\n", position)
            if next_line < 0:
                return found
            position = next_line + 1
            continue
        if isinstance(value, dict):
            found.append(value)


def gather_bulk_run(path: Path) -> BulkRun | None:
    objects = read_concatenated_json(path)
    if not objects:
        return None
    summary = next((o for o in objects if "files" in o and isinstance(o["files"], dict)), {})
    changed = [o for o in objects if "relative" in o]
    return BulkRun(backup_dir=summary.get("backup_dir"), files=dict(summary.get("files", {})),
                   secrets_replaced=sum(int(o.get("redactions") or 0) for o in changed),
                   lines_changed=sum(int(o.get("changed_lines") or 0) for o in changed),
                   left_behind=sum(int(o.get("residual_findings") or 0) for o in changed))


def gather_bulk_scan(path: Path) -> BulkScan | None:
    if not path.is_file():
        return None
    kinds: Counter[tuple[str, str]] = Counter()
    kind_files: dict[tuple[str, str], set[str]] = {}
    files: set[str] = set()
    running = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            finding = json.loads(line)
            key = (str(finding.get("rule_id")), str(finding.get("tier")))
            kinds[key] += 1
            kind_files.setdefault(key, set()).add(finding.get("file", ""))
            files.add(finding.get("file", ""))
            running += bool(finding.get("running_session"))
    scanned = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
    return BulkScan(
        scanned=scanned, findings=sum(kinds.values()), files=len(files),
        in_running_sessions=running,
        kinds=[SecretKind(kind=k[0], tier=k[1], found=n, files=len(kind_files[k]))
               for k, n in kinds.most_common()])


def gather_backups(folder: Path, names: SessionNames) -> list[Backup]:
    if not folder.is_dir():
        return []
    backups = []
    for path in sorted(p for p in folder.iterdir() if p.is_dir()):
        match = _STAMP.match(path.name)
        made = (datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
                .isoformat() if match else None)
        session = match.group(2) if match else None
        num_bytes, files = tree_size(path)
        backups.append(Backup(folder=str(path), made=made,
                              reason=f"session end, {names.label(session)}" if session
                              else "bulk run", bytes=num_bytes, files=files))
    return backups


def gather_redaction(places: Places) -> RedactionView:
    locations = places.status
    running = running_sessions(locations.claude_home)
    names = SessionNames(running={r["sessionId"]: r["name"] for r in running if r.get("name")},
                         episodes_dir=locations.episodes_dir)
    records = read_jsonl(locations.scrub_log)
    files = [f for r in records for f in r.get("files", [])]
    session_end = SessionEndRuns(
        runs=len(records), by_status=dict(Counter(r.get("status", "?") for r in records)),
        files_changed=sum(1 for f in files if f.get("status") == "redacted"),
        files_unchanged=sum(1 for f in files if f.get("status") == "unchanged"),
        files_failed=sum(1 for f in files if str(f.get("status", "")).startswith("failed")),
        secrets_replaced=sum(int(f.get("redactions") or 0) for f in files),
        lines_changed=sum(int(f.get("changed_lines") or 0) for f in files),
        left_behind=sum(int(f.get("residual_findings") or 0) for f in files))
    recent = [Run(ts=r["ts"], session=names.label(r.get("session_id", "?")),
                  status=r.get("status", "?"), files=len(r.get("files", [])),
                  files_changed=sum(1 for f in r.get("files", [])
                                    if f.get("status") == "redacted"),
                  secrets_replaced=sum(int(f.get("redactions") or 0)
                                       for f in r.get("files", [])),
                  failed=[f"{f.get('relative') or f.get('path')}: {f['status']}"
                          for f in r.get("files", [])
                          if str(f.get("status", "")).startswith("failed")])
              for r in sorted(records, key=lambda r: parse_moment(r["ts"]),
                              reverse=True)[:RECENT_RUNS]]
    return RedactionView(session_end=session_end, recent=recent,
                         bulk_run=gather_bulk_run(places.bulk_run),
                         bulk_scan=gather_bulk_scan(places.findings),
                         backups=gather_backups(places.backups_dir, names))


def render_redaction(view: RedactionView, ui: Ui) -> list[RenderableType]:
    s = view.session_end
    statuses = ", ".join(f"{n} {status}" for status, n in s.by_status.items()) or "none yet"
    out: list[RenderableType] = [ui.heading("At session end",
                                            "each ended session's transcripts are scrubbed")]
    grid = ui.grid()
    grid.add_row("runs", f"{s.runs} ({statuses})")
    grid.add_row("files", f"{s.files_changed} changed, {s.files_unchanged} already clean, "
                 f"{s.files_failed} failed")
    grid.add_row("secrets replaced", f"{s.secrets_replaced:,} on {plural(s.lines_changed, 'line')}")
    grid.add_row("left behind", ui.styled(f"{s.left_behind}", "bad" if s.left_behind else "good"))
    grid.add_row("by kind", ui.styled("not recorded for runs at session end", "dim"))
    out.append(grid)
    if view.recent:
        table = ui.table("when", "session", "result", "files", "changed", "secrets",
                         right=("files", "changed", "secrets"))
        for run in view.recent:
            result = ui.styled(run.status, "bad" if run.status == "failed" else "")
            table.add_row(ui.styled(when(run.ts), "dim"), run.session, result, str(run.files),
                          str(run.files_changed), str(run.secrets_replaced))
        out += [Text(""), table]
        for run in view.recent:
            for failure in run.failed:
                out.append(Text.assemble(ui.styled("failed ", "bad"), failure))

    if view.bulk_run:
        bulk = view.bulk_run
        out.append(ui.heading("Last bulk run", "every transcript and memory file at once"))
        grid = ui.grid()
        grid.add_row("files", ", ".join(f"{n:,} {state}" for state, n in bulk.files.items()))
        grid.add_row("secrets replaced", f"{bulk.secrets_replaced:,} on "
                     f"{plural(bulk.lines_changed, 'line')}")
        grid.add_row("left behind", ui.styled(f"{bulk.left_behind}",
                                              "bad" if bulk.left_behind else "good"))
        if bulk.files.get("skipped"):
            grid.add_row(ui.styled("skipped", "warn"),
                         f"{bulk.files['skipped']:,} files of sessions that were running; "
                         "they still hold their secrets until scrubbed")
        out.append(grid)

    if view.bulk_scan:
        scan = view.bulk_scan
        out.append(ui.heading("Secrets by kind",
                              f"from the bulk scan of {when(scan.scanned)}: "
                              f"{scan.findings:,} found in {plural(scan.files, 'file')}"))
        table = ui.table("kind", "how sure", "found", "files", "", right=("found", "files"))
        top = max([k.found for k in scan.kinds] + [1])
        for kind in scan.kinds:
            table.add_row(kind.kind, kind.tier, f"{kind.found:,}", f"{kind.files:,}",
                          ui.bar(kind.found, top, 16, "warn"))
        out.append(table)

    out.append(ui.heading(f"Backups: {size(view.backup_bytes)}",
                          "the original files, secrets included"))
    if not view.backups:
        out.append(ui.styled("none", "dim"))
    else:
        table = ui.table("made", "why", "size", "files", right=("size", "files"))
        for backup in view.backups:
            table.add_row(ui.styled(when(backup.made) if backup.made else "-", "dim"),
                          backup.reason, size(backup.bytes), f"{backup.files:,}")
        out.append(table)
        out.append(ui.styled(f"These hold secrets in plain text, under "
                             f"{Path(view.backups[0].folder).parent}. Delete one once its "
                             "scrubbed files are checked.", "warn"))
    return out
