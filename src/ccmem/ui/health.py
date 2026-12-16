"""`mem status`: is it installed and running. The hook in each Claude Code event, which
open sessions have it, the meaning-search service (device, model, memory), the notes index,
the memory check (notes merged as repeats, contradictions open) and background error
files."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from rich.console import RenderableType
from rich.text import Text

from ccmem import status as sidecar
from ccmem.dedupe import DedupeHistory, history, short
from ccmem.activity import LOCAL_ZONE, read_jsonl
from ccmem.ui.places import Places
from ccmem.ui.theme import Ui, millis, plural, size
from ccmem.vocabulary import LOCAL

HOOK_EVENTS = {
    "SessionStart": "rebuilds the index when a note changed",
    "UserPromptSubmit": "searches memory after each prompt and pastes matches",
    "PreToolUse": (f"reminds Claude of {LOCAL.reader_possessive} words and rules before a commit, "
                   "push, merge or post"),
    "PostToolUse": "searches memory after each main-thread tool call and pastes matches",
    "SessionEnd": "scrubs secrets from the transcript and summarises the session",
}
"""The events ccmem hooks into, and what it does in each."""
SERVICE_WINDOW_HOURS = 24
SHOWN_MERGES = 5
SHOWN_CONTRADICTIONS = 5


@dataclass
class HookEvent:
    event: str
    installed: bool
    does: str


@dataclass
class OpenSession:
    session_id: str
    name: str
    started: str
    connected: bool
    searches: int
    pastes: int


@dataclass
class Service:
    running: bool
    error: str | None
    pid: int | None
    model: str | None
    device: str | None
    on_gpu: bool
    vectors: int | None
    documents: int | None
    started: str | None
    reloaded: str | None
    last_build_error: str | None
    memory_bytes: int | None
    """Resident memory of the service process."""
    gpu_mib: int | None
    search_ms_typical: float | None
    """Time the service spends on one search."""
    hook_ms_typical: float | None
    """Round trip as the hook sees it."""
    searches_with: int
    searches_without: int
    down_since: str | None
    down_reason: str | None


@dataclass
class IndexFreshness:
    built: str | None
    memory_notes: int
    summary_documents: int
    out_of_date: bool


@dataclass
class StatusView:
    hooks: list[HookEvent]
    pasting_on: bool
    sessions: list[OpenSession]
    service: Service
    index: IndexFreshness
    error_files: dict[str, str]
    memory_check: DedupeHistory

    @property
    def connected(self) -> int:
        return sum(1 for s in self.sessions if s.connected)

    @property
    def installed(self) -> bool:
        return all(h.installed for h in self.hooks)


# --------------------------------------------------------------------------- gather


def process_memory(pid: int) -> int | None:
    """Resident memory of a process in bytes, from /proc."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def gpu_memory(pid: int) -> int | None:
    """GPU memory the process holds in MiB, from nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) == 2 and fields[0] == str(pid) and fields[1].isdigit():
            return int(fields[1])
    return None


def expected_events(data_dir: Path) -> list[str]:
    """The events scripts/install-hooks.sh installs, from data/hooks.json."""
    path = data_dir / "hooks.json"
    if path.is_file():
        return list(json.loads(path.read_text()).get("hooks", {}))
    return list(HOOK_EVENTS)


def gather_service(places: Places, recalls: list[dict],
                   memory_of: Callable[[int], int | None] = process_memory,
                   gpu_of: Callable[[int], int | None] = gpu_memory) -> Service:
    state = sidecar.meaning_service_state(places.status, recalls)
    info = state.info or {}
    pid = info.get("pid")
    device = info.get("device")
    on_gpu = bool(device and device.startswith("cuda"))
    return Service(
        running=state.running, error=state.error, pid=pid, model=info.get("model"),
        device=device, on_gpu=on_gpu, vectors=info.get("vectors"),
        documents=info.get("documents"), started=info.get("started"),
        reloaded=info.get("reloaded"), last_build_error=info.get("last_error"),
        memory_bytes=memory_of(pid) if pid else None,
        gpu_mib=gpu_of(pid) if pid and on_gpu else None,
        search_ms_typical=info.get("search_ms_typical"), hook_ms_typical=state.hook_ms_typical,
        searches_with=state.searches_with, searches_without=state.searches_without,
        down_since=state.down_since, down_reason=state.down_reason)


def gather_status(places: Places, memory_of: Callable[[int], int | None] = process_memory,
                  gpu_of: Callable[[int], int | None] = gpu_memory) -> StatusView:
    locations = places.status
    install = sidecar.hook_install(locations.claude_home)
    hooks = [HookEvent(event=event, installed=event in install.events,
                       does=HOOK_EVENTS.get(event, ""))
             for event in expected_events(places.data_dir)]
    running = sidecar.running_sessions(locations.claude_home)
    names = sidecar.SessionNames(
        running={r["sessionId"]: r["name"] for r in running if r.get("name")},
        episodes_dir=locations.episodes_dir)
    since = datetime.now(LOCAL_ZONE) - timedelta(hours=SERVICE_WINDOW_HOURS)
    recalls = sidecar.within(read_jsonl(locations.recall_log), since)
    sessions = [OpenSession(session_id=s.session_id, name=names.running.get(s.session_id)
                            or s.label, started=s.started, connected=s.hook_loaded,
                            searches=s.searches, pastes=s.pasted)
                for s in sidecar.live_sessions(locations, names)]
    index = sidecar.index_state(locations, [])
    return StatusView(
        hooks=hooks, pasting_on=install.injection_on, sessions=sessions,
        service=gather_service(places, recalls, memory_of, gpu_of),
        index=IndexFreshness(built=index.built, memory_notes=index.memory_notes,
                             summary_documents=index.summary_documents,
                             out_of_date=index.out_of_date),
        error_files=sidecar.error_files(locations.state_dir),
        memory_check=history(places.data_dir / "dedupe"))


# --------------------------------------------------------------------------- render


def mark(ui: Ui, ok: bool, warn: bool = False) -> Text:
    """A coloured dot in colour, a word in plain output."""
    if ui.plain:
        return Text("ok  " if ok else "WARN" if warn else "NO  ")
    return ui.styled("●", "good" if ok else "warn" if warn else "bad")


def service_lines(ui: Ui, service: Service) -> list[RenderableType]:
    lines: list[RenderableType] = []
    if not service.running:
        lines.append(Text.assemble(mark(ui, False), " ", ui.styled("Meaning search is down", "bad"),
                                   f": {service.error}"))
        lines.append(ui.styled("    Searches run on keywords and names only until it is back. "
                               "Start it: systemctl --user start ccm.d", "dim"))
        if service.down_since:
            lines.append(ui.styled(
                f"    {service.searches_without} searches in the last {SERVICE_WINDOW_HOURS} "
                f"hours ran on keywords and names only, since "
                f"{sidecar.clock(service.down_since)}", "warn"))
    elif service.down_since:
        lines.append(Text.assemble(mark(ui, False, warn=True), " ",
                                   ui.styled("Meaning search was down", "warn"),
                                   f" from {sidecar.clock(service.down_since)}: "
                                   f"{service.down_reason}"))
    if service.running:
        where = "GPU" if service.on_gpu else "CPU"
        lines.append(Text.assemble(mark(ui, True), " ", "Meaning search running on ",
                                   ui.styled(where, "good" if service.on_gpu else "warn"),
                                   f" ({service.device})"))
        grid = ui.grid()
        grid.add_row("model", service.model or "-")
        grid.add_row("process", f"pid {service.pid}, up since "
                     f"{sidecar.clock(service.started) if service.started else '-'}")
        memory = size(service.memory_bytes) if service.memory_bytes else "not known"
        if service.gpu_mib is not None:
            memory += f" of RAM, {service.gpu_mib:,} MiB of GPU memory"
        grid.add_row("memory", memory)
        grid.add_row("holds", f"{service.vectors or 0:,} passages from "
                     f"{service.documents or 0:,} notes and summaries")
        grid.add_row("search time", f"{millis(service.search_ms_typical)} in the service, "
                     f"{millis(service.hook_ms_typical)} as the hook sees it")
        grid.add_row(f"last {SERVICE_WINDOW_HOURS} h",
                     f"{service.searches_with:,} searches used it, "
                     f"{service.searches_without:,} ran without it")
        if service.last_build_error:
            grid.add_row(ui.styled("last update", "bad"), service.last_build_error)
        lines.append(grid)
    return lines


def render_status(view: StatusView, ui: Ui) -> list[RenderableType]:
    out: list[RenderableType] = [ui.heading("Hooks", "where ccmem runs inside Claude Code")]
    for hook in view.hooks:
        out.append(Text.assemble(mark(ui, hook.installed), " ",
                                 Text(f"{hook.event:<17}", "bold" if not ui.plain else ""),
                                 ui.styled(hook.does if hook.installed
                                           else "NOT INSTALLED: run scripts/install-hooks.sh",
                                           "dim" if hook.installed else "bad")))
    out.append(Text.assemble(mark(ui, view.pasting_on, warn=True), " ",
                             "Pasting into sessions is " + ("on" if view.pasting_on else
                                                            "OFF (CCM_INJECT=0): searches are "
                                                            "logged, nothing is pasted")))
    out.append(ui.heading("Meaning search", "the service that finds notes close in meaning"))
    out += service_lines(ui, view.service)

    restart = len(view.sessions) - view.connected
    out.append(ui.heading(
        "Open Claude sessions",
        f"{view.connected} connected, {restart} need a restart to load the hook"))
    table = ui.table("", "session", "started", "searches", "pastes",
                     right=("searches", "pastes"))
    for s in view.sessions:
        table.add_row(mark(ui, s.connected, warn=True), Text(s.name),
                      ui.styled(s.started, "dim"),
                      str(s.searches) if s.connected else ui.styled("restart", "warn"),
                      str(s.pastes) if s.connected else "")
    out.append(table if view.sessions else ui.styled("no Claude sessions are open", "dim"))

    index = view.index
    out.append(ui.heading("Search index"))
    out.append(Text.assemble(
        mark(ui, not index.out_of_date, warn=True), " ",
        f"built {index.built or 'never'}: {plural(index.memory_notes, 'memory note')} and "
        f"{plural(index.summary_documents, 'session summary document')}, ",
        ui.styled("out of date: mem index --notes", "warn") if index.out_of_date
        else ui.styled("up to date", "good")))
    out += memory_check_lines(view.memory_check, ui)
    if view.error_files:
        out.append(ui.heading("Background errors", "last line of each error file"))
        for name, line in view.error_files.items():
            out.append(Text.assemble(mark(ui, False), f" {name}: ", ui.styled(line, "bad")))
    return out


def memory_check_lines(found: DedupeHistory, ui: Ui) -> list[RenderableType]:
    """Counts of merges and open contradictions, the latest merges and the open pairs."""
    undone = sum(1 for m in found.merges if m.undone)
    out: list[RenderableType] = [ui.heading(
        "Repeated and contradicting notes",
        f"{plural(found.merges_kept, 'merge')} ({found.notes_merged} notes absorbed)"
        + (f", {undone} undone" if undone else "")
        + f", {len(found.contradictions)} contradictions open; mem dedupe --list")]
    for merge in [m for m in found.merges if not m.undone][:SHOWN_MERGES]:
        out.append(Text.assemble(
            mark(ui, True), " ", ui.styled(f"{sidecar.clock(merge.ts)}  ", "dim"),
            f"kept {short(merge.survivor)}", ui.styled(
                f"  absorbed {', '.join(short(a) for a in merge.absorbed)}", "dim")))
    for found_pair in found.contradictions[:SHOWN_CONTRADICTIONS]:
        a, b = found_pair.notes
        out.append(Text.assemble(mark(ui, False, warn=True), " ",
                                 f"{short(a)} vs {short(b)}: ",
                                 ui.styled(found_pair.reason, "warn")))
    if not found.merges and not found.contradictions:
        out.append(ui.styled("no merges and no contradictions yet", "dim"))
    return out
