"""Session episodes: what a Claude Code session asked, decided, learned and left open.

    .venv/bin/python -m ccmem.episodes backfill [--days N] [--workers 4]
    .venv/bin/python -m ccmem.episodes session <transcript.jsonl> [--refresh-index]
    .venv/bin/python -m ccmem.episodes extract --sample 30 --out data/episodes/sample
    .venv/bin/python -m ccmem.episodes digest <transcript.jsonl>

A transcript is split into segments at compaction boundaries. Each segment becomes a
digest: the user's prompts verbatim, Claude's replies trimmed, one line per tool call and
tool errors, every line tagged with a short reference to its transcript record. Tool
output is left out. Every string passes through redact_text before it is kept.

Haiku turns a digest into an episode: a title, the goal, the outcome, and items of five
kinds (decision, correction, fact, open thread, dead end), each citing the digest lines it
came from. Calls are cached by digest text.

Each session's episodes are stored as EPISODES_DIR/<session_id>.json together with the
transcript size and mtime they were made from, so a session is extracted again only when
its transcript changed. episode_notes() turns them into Note documents for the notes index.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from ccmem.episodes_store import (
    EPISODE_FOLDER,
    EPISODES_DIR,
    episode_document_id,
    episode_path,
)
from ccmem.llm import LlmCallError, Usage, _cached_call
from ccmem.notes import Note
from ccmem.paths import DATA_DIR, PROJECTS_ROOT
from ccmem.prompts import human_text
from ccmem.redact import redact_text
from ccmem.tool_events import summarise_tool_use
from ccmem.vocabulary import LOCAL

EPISODE_CACHE = DATA_DIR / "cache" / "episodes"
MIN_PROMPTS = 2
"""Sessions with fewer typed prompts hold too little to extract."""
ITEMS_PER_DOCUMENT = 20
"""A long episode is indexed as several documents so one match does not pull in all of it."""
PROMPT_CHARS = 3000
REPLY_CHARS = 800
TOOL_ERROR_CHARS = 300
DIGEST_PART_CHARS = 150_000
"""Digest text per Haiku call; a longer segment is split into parts at line boundaries."""
EXTRACT_TIMEOUT_SECONDS = 600


class ItemKind(StrEnum):
    DECISION = "decision"
    CORRECTION = "correction"
    FACT = "fact"
    OPEN_THREAD = "open_thread"
    DEAD_END = "dead_end"


SPEAKER = LOCAL.transcript_label
"""The speaker tag of the user's lines in a digest."""
USER = LOCAL.user_label

EPISODE_PROMPT = f"""\
You read the digest of one Claude Code working session (on stdin) and write down what a \
future session would need to know. {SPEAKER} lines are what {USER} typed; CLAUDE lines are \
the assistant's replies; TOOL lines are tool calls. Each line starts with a reference like \
[r12].

Return:
- title: a few words naming the work.
- goal: what {USER} wanted, in one or two sentences.
- outcome: where the work stood at the end of the digest: what was done, shipped, \
verified or left, with branch, PR and ticket names.
- items: only things worth remembering beyond this session, each with the references of \
the lines it rests on:
  - decision: a choice {USER} made or approved, and why.
  - correction: {USER} told Claude it was wrong or should work differently. State the rule \
to follow next time, in general terms.
  - fact: a durable fact about a system, codebase, tool or person that a later session \
would otherwise have to rediscover (where something lives, how it behaves, a trap).
  - open_thread: work left unfinished, with where it stands.
  - dead_end: an approach that was tried and dropped, and why.

Write plain, specific sentences with the names that matter (repos, files, tickets, PRs, \
sites, hosts). Leave out routine steps and anything only true for the moment. An empty \
list is fine."""

EPISODE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "goal": {"type": "string"},
        "outcome": {"type": "string"},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": [k.value for k in ItemKind]},
                    "text": {"type": "string"},
                    "refs": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["kind", "text", "refs"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["title", "goal", "outcome", "items"],
    "additionalProperties": False,
}


# ------------------------------------------------------------------------- digest


@dataclass
class DigestLine:
    ref: str
    record_uuid: str
    timestamp: str
    text: str


@dataclass
class Segment:
    """One stretch of a session between compactions."""

    session_id: str
    index: int
    lines: list[DigestLine] = field(default_factory=list)
    human_prompts: int = 0

    @property
    def started(self) -> str:
        return self.lines[0].timestamp if self.lines else ""

    @property
    def ended(self) -> str:
        return self.lines[-1].timestamp if self.lines else ""

    def text_parts(self) -> list[str]:
        """The digest text, split at line boundaries into parts of at most
        DIGEST_PART_CHARS."""
        parts: list[str] = []
        current: list[str] = []
        size = 0
        for line in self.lines:
            rendered = f"[{line.ref}] {line.text}"
            if current and size + len(rendered) > DIGEST_PART_CHARS:
                parts.append("\n".join(current))
                current, size = [], 0
            current.append(rendered)
            size += len(rendered) + 1
        if current:
            parts.append("\n".join(current))
        return parts


@dataclass
class SessionDigest:
    session_id: str
    transcript: str
    cwd: str
    titles: list[str]
    pr_links: list[str]
    segments: list[Segment]

    def header(self) -> str:
        lines = [f"session {self.session_id}", f"cwd {self.cwd}"]
        if self.titles:
            lines.append(f"titles {' | '.join(self.titles)}")
        if self.pr_links:
            lines.append(f"PRs {' '.join(self.pr_links)}")
        return "\n".join(lines)


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " [...]"


def _clean(text: str, limit: int) -> str:
    return redact_text(_clip(text, limit)).text.replace("\n", " / ")


def _tool_result_error(block: dict[str, Any]) -> str | None:
    if not block.get("is_error"):
        return None
    content = block.get("content")
    if isinstance(content, list):
        content = " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
    return str(content or "")


def build_digest(transcript: Path, include_sidechain: bool = False) -> SessionDigest:
    """Digest of a main-session transcript; subagent records are left out unless
    include_sidechain is set (to digest a subagent's own transcript)."""
    session_id = transcript.stem
    segments = [Segment(session_id, 0)]
    cwd = ""
    titles: list[str] = []
    pr_links: list[str] = []
    counter = 0

    def add(record: dict[str, Any], text: str) -> None:
        nonlocal counter
        counter += 1
        segments[-1].lines.append(DigestLine(f"r{counter}", str(record.get("uuid", "")),
                                             str(record.get("timestamp", "")), text))

    for raw in transcript.open(errors="replace"):
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            continue
        kind = record.get("type")
        if kind in ("ai-title", "custom-title"):
            title = record.get("aiTitle") or record.get("customTitle")
            if title and title not in titles:
                titles.append(redact_text(str(title)).text)
            continue
        if kind == "pr-link":
            link = f"{record.get('prRepository')}#{record.get('prNumber')}"
            if link not in pr_links:
                pr_links.append(link)
            continue
        if kind == "system" and record.get("subtype") == "compact_boundary":
            segments.append(Segment(session_id, len(segments)))
            continue
        if ((record.get("isSidechain") and not include_sidechain) or record.get("isMeta")
                or record.get("isCompactSummary")):
            continue
        cwd = cwd or str(record.get("cwd") or "")
        content = record.get("message", {}).get("content")
        if kind == "user":
            if isinstance(content, str):
                human = human_text(content)
                if human:
                    segments[-1].human_prompts += 1
                    add(record, f"{SPEAKER} {str(record.get('timestamp', ''))[11:16]}Z: "
                                + _clean(human, PROMPT_CHARS))
            elif isinstance(content, list):
                for block in content:
                    if block.get("type") == "tool_result":
                        error = _tool_result_error(block)
                        if error is not None:
                            add(record, "TOOL ERROR: " + _clean(error, TOOL_ERROR_CHARS))
                    elif block.get("type") == "text":
                        human = human_text(str(block.get("text", "")))
                        if human:
                            segments[-1].human_prompts += 1
                            add(record, f"{SPEAKER}: " + _clean(human, PROMPT_CHARS))
        elif kind == "assistant" and isinstance(content, list):
            for block in content:
                if block.get("type") == "text" and str(block.get("text", "")).strip():
                    add(record, "CLAUDE: " + _clean(str(block["text"]), REPLY_CHARS))
                elif block.get("type") == "tool_use":
                    tool_input = block.get("input") if isinstance(block.get("input"), dict) else {}
                    add(record, "TOOL " + redact_text(
                        summarise_tool_use(str(block.get("name")), tool_input)).text)
    return SessionDigest(session_id, str(transcript), redact_text(cwd).text, titles,
                         pr_links, [s for s in segments if s.lines])


# ------------------------------------------------------------------------ episodes


@dataclass
class EpisodeItem:
    kind: ItemKind
    text: str
    refs: list[str]
    record_uuids: list[str]


@dataclass
class Episode:
    session_id: str
    segment: int
    part: int
    started: str
    ended: str
    title: str
    goal: str
    outcome: str
    items: list[EpisodeItem]


def extract_segment(digest: SessionDigest, segment: Segment, usage: Usage,
                    lock: threading.Lock) -> list[Episode]:
    by_ref = {line.ref: line.record_uuid for line in segment.lines}
    episodes: list[Episode] = []
    for part, text in enumerate(segment.text_parts()):
        stdin_text = f"{digest.header()}\nsegment {segment.index} part {part}\n\n{text}"
        out = _cached_call(EPISODE_CACHE, stdin_text, EPISODE_PROMPT, stdin_text,
                           EPISODE_SCHEMA, usage, lock, timeout=EXTRACT_TIMEOUT_SECONDS)
        items = [
            EpisodeItem(ItemKind(item["kind"]), item["text"], list(item["refs"]),
                        [by_ref[r.strip("[]")] for r in item["refs"] if r.strip("[]") in by_ref])
            for item in out["items"]
        ]
        episodes.append(Episode(digest.session_id, segment.index, part, segment.started,
                                segment.ended, out["title"], out["goal"], out["outcome"],
                                items))
    return episodes


# -------------------------------------------------------------------------- store


def needs_extraction(transcript: Path) -> bool:
    """True when no stored episodes match the transcript's current size and mtime."""
    path = episode_path(transcript.stem)
    if not path.is_file():
        return True
    stat = transcript.stat()
    stored = json.loads(path.read_text())
    return (stored.get("transcript_size"), stored.get("transcript_mtime_ns")) != (
        stat.st_size, stat.st_mtime_ns)


def session_record(digest: SessionDigest, episodes: list[Episode], stat: Any) -> dict[str, Any]:
    return {"session_id": digest.session_id, "transcript": digest.transcript,
            "transcript_size": stat.st_size, "transcript_mtime_ns": stat.st_mtime_ns,
            "cwd": digest.cwd, "titles": digest.titles, "pr_links": digest.pr_links,
            "digest_chars": sum(len(t) for s in digest.segments for t in s.text_parts()),
            "human_prompts": sum(s.human_prompts for s in digest.segments),
            "episodes": [asdict(e) for e in episodes]}


def write_json_atomically(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{time.monotonic_ns()}.tmp")
    tmp.write_text(json.dumps(content, indent=1))
    tmp.replace(path)


def extract_session(transcript: Path, usage: Usage, lock: threading.Lock) -> Path:
    """Extract and store one session's episodes. A session with fewer than MIN_PROMPTS
    typed prompts is stored with no episodes, so it is not read again until it changes."""
    stat = transcript.stat()
    digest = build_digest(transcript)
    episodes: list[Episode] = []
    if is_worth_extracting(digest, MIN_PROMPTS):
        episodes = [e for s in digest.segments for e in extract_segment(digest, s, usage, lock)]
    path = episode_path(digest.session_id)
    write_json_atomically(path, session_record(digest, episodes, stat))
    return path


KIND_ORDER = (ItemKind.CORRECTION, ItemKind.DECISION, ItemKind.OPEN_THREAD, ItemKind.DEAD_END,
              ItemKind.FACT)


def episode_notes(episodes_dir: Path | None = None) -> list[Note]:
    """Every stored episode as index documents: the title is the name, the goal the
    description, and the body the outcome followed by the items, corrections first. A long
    episode is split into documents of ITEMS_PER_DOCUMENT items; only the first carries the
    outcome."""
    notes: list[Note] = []
    for path in sorted((episodes_dir or EPISODES_DIR).glob("*.json")):
        record = json.loads(path.read_text())
        for episode in record["episodes"]:
            items = sorted(episode["items"], key=lambda i: KIND_ORDER.index(ItemKind(i["kind"])))
            chunks = [items[i:i + ITEMS_PER_DOCUMENT]
                      for i in range(0, len(items), ITEMS_PER_DOCUMENT)] or [[]]
            for chunk_index, chunk in enumerate(chunks):
                lines = [f"Outcome: {episode['outcome']}", ""] if chunk_index == 0 else []
                lines += [f"- {item['kind'].replace('_', ' ')}: {item['text']}" for item in chunk]
                notes.append(Note(
                    id=episode_document_id(record["session_id"], episode["segment"],
                                           episode["part"], chunk_index),
                    folder=EPISODE_FOLDER, path=path, name=episode["title"],
                    description=episode["goal"], kind="episode", as_of=episode["ended"],
                    body="\n".join(lines), links=()))
    return notes


# --------------------------------------------------------------------------- sample


def is_worth_extracting(digest: SessionDigest, min_prompts: int) -> bool:
    return sum(s.human_prompts for s in digest.segments) >= min_prompts


def sample_transcripts(days: float, count: int, min_prompts: int, seed: int,
                       exclude_cwd: str) -> list[SessionDigest]:
    cutoff = time.time() - days * 86400
    candidates = sorted(p for p in PROJECTS_ROOT.glob("*/*.jsonl")
                        if p.stat().st_mtime >= cutoff and p.stat().st_size > 0)
    random.Random(seed).shuffle(candidates)
    chosen: list[SessionDigest] = []
    for path in candidates:
        try:
            digest = build_digest(path)
        except PermissionError:
            continue
        if exclude_cwd and exclude_cwd in digest.cwd:
            continue
        if is_worth_extracting(digest, min_prompts):
            chosen.append(digest)
        if len(chosen) == count:
            break
    return chosen


def cmd_extract(args: argparse.Namespace) -> int:
    digests = sample_transcripts(args.days, args.sample, args.min_prompts, args.seed,
                                 args.exclude_cwd)
    args.out.mkdir(parents=True, exist_ok=True)
    usage = Usage()
    lock = threading.Lock()
    failures: list[str] = []

    def work(digest: SessionDigest) -> None:
        try:
            episodes = [e for s in digest.segments for e in extract_segment(digest, s, usage, lock)]
        except LlmCallError as error:
            failures.append(f"{digest.session_id}: {error}")
            return
        record = {"session_id": digest.session_id, "transcript": digest.transcript,
                  "cwd": digest.cwd, "titles": digest.titles, "pr_links": digest.pr_links,
                  "digest_chars": sum(len(t) for s in digest.segments for t in s.text_parts()),
                  "human_prompts": sum(s.human_prompts for s in digest.segments),
                  "episodes": [asdict(e) for e in episodes]}
        (args.out / f"{digest.session_id}.json").write_text(json.dumps(record, indent=1))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, digests))
    print(f"sessions {len(digests)}, failed {len(failures)}, calls {usage.calls}, "
          f"cached {usage.cached}, input {usage.input_tokens + usage.cache_read_tokens + usage.cache_creation_tokens}, "
          f"output {usage.output_tokens}, cost ${usage.cost_usd:.2f}")
    for failure in failures:
        print(f"  failed {failure}", file=sys.stderr)
    return 1 if failures else 0


def cmd_backfill(args: argparse.Namespace) -> int:
    cutoff = time.time() - args.days * 86400
    pending = []
    for path in sorted(PROJECTS_ROOT.glob("*/*.jsonl")):
        try:
            if path.stat().st_mtime >= cutoff and path.stat().st_size and needs_extraction(path):
                pending.append(path)
        except PermissionError:
            continue
    usage = Usage()
    lock = threading.Lock()
    failures: list[str] = []
    done = 0

    def work(path: Path) -> None:
        nonlocal done
        try:
            extract_session(path, usage, lock)
        except (LlmCallError, OSError) as error:
            with lock:
                failures.append(f"{path.stem}: {error}")
            return
        with lock:
            done += 1
            if done % 25 == 0:
                print(f"{done}/{len(pending)} sessions, ${usage.cost_usd:.2f}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, pending))
    print(f"extracted {done}/{len(pending)} sessions, failed {len(failures)}, "
          f"calls {usage.calls}, cached {usage.cached}, cost ${usage.cost_usd:.2f}")
    for failure in failures:
        print(f"  failed {failure}", file=sys.stderr)
    return 1 if failures else 0


def item_counts(episodes: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(item["kind"] for episode in episodes for item in episode["items"])
    return {kind.value: counts[kind.value] for kind in ItemKind if counts[kind.value]}


def judge_pasted_outcomes(transcript: Path) -> None:
    """Judge what became of the memory units pasted into the session (ccmem.outcomes); the
    run, and any failure, is logged to the activity log."""
    from ccmem.activity import Activity, log_activity
    from ccmem.hook import SHADOW_LOG
    from ccmem.outcomes import judge_and_record

    try:
        judge_and_record([transcript.stem], SHADOW_LOG, reason="session summarised")
    except (OSError, ValueError) as error:
        log_activity(Activity.OUTCOMES_JUDGED, session_id=transcript.stem,
                     reason="session summarised", failures=[f"{type(error).__name__}: {error}"])


def cmd_session(args: argparse.Namespace) -> int:
    """Extract one session and log the outcome, judge what became of the memory pasted into
    it, then rebuild the notes and session indexes when asked."""
    from ccmem.activity import Activity, log_activity

    usage = Usage()
    started = time.perf_counter()
    session_id = args.transcript.stem
    try:
        stored = json.loads(extract_session(args.transcript, usage, threading.Lock()).read_text())
    except (LlmCallError, OSError) as error:
        log_activity(Activity.EXTRACTION, session_id=session_id, status="failed",
                     error=f"{type(error).__name__}: {error}", calls=usage.calls,
                     cost_usd=round(usage.cost_usd, 4),
                     seconds=round(time.perf_counter() - started, 1))
        print(f"episode extraction failed for {args.transcript}: {error}", file=sys.stderr)
        judge_pasted_outcomes(args.transcript)
        return 1
    episodes = stored["episodes"]
    log_activity(Activity.EXTRACTION, session_id=session_id,
                 status="extracted" if episodes else "too short",
                 human_prompts=stored["human_prompts"], episodes=len(episodes),
                 items=item_counts(episodes), calls=usage.calls, cached=usage.cached,
                 cost_usd=round(usage.cost_usd, 4),
                 seconds=round(time.perf_counter() - started, 1))
    judge_pasted_outcomes(args.transcript)
    if args.refresh_index:
        from ccmem.hook import IndexScope, start_index_refresh

        start_index_refresh(IndexScope.ALL, f"episodes extracted for {session_id}")
    return 0


def cmd_digest(args: argparse.Namespace) -> int:
    digest = build_digest(args.transcript)
    print(digest.header())
    for segment in digest.segments:
        for part, text in enumerate(segment.text_parts()):
            print(f"\n== segment {segment.index} part {part} "
                  f"({segment.human_prompts} prompts, {len(text)} chars)\n{text}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ccmem.episodes", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="extract episodes for a sample of sessions")
    extract.add_argument("--sample", type=int, default=30)
    extract.add_argument("--days", type=float, default=30)
    extract.add_argument("--min-prompts", type=int, default=5)
    extract.add_argument("--seed", type=int, default=1)
    extract.add_argument("--exclude-cwd", default="ccmem")
    extract.add_argument("--workers", type=int, default=4)
    extract.add_argument("--out", type=Path, required=True)
    extract.set_defaults(run=cmd_extract)
    backfill = commands.add_parser("backfill", help="extract every changed session")
    backfill.add_argument("--days", type=float, default=36500)
    backfill.add_argument("--workers", type=int, default=4)
    backfill.set_defaults(run=cmd_backfill)
    session = commands.add_parser("session", help="extract one session")
    session.add_argument("transcript", type=Path)
    session.add_argument("--refresh-index", action="store_true")
    session.set_defaults(run=cmd_session)
    digest = commands.add_parser("digest", help="print one transcript's digest")
    digest.add_argument("transcript", type=Path)
    digest.set_defaults(run=cmd_digest)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
