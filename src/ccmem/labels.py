"""Mine evaluation label sets from transcripts and notes.

Sets written to data/labels/<set>.jsonl, one row per cue:
  {id, set, cue: {prompt, tool_events}, relevant: [note_id], created, source_session}

- missed_recall: human prompts whose text, or whose following tool calls in the same
  turn, mention a distinctive entity of a note, in sessions that never touched that note.
- ack: short acknowledgement prompts ("continue", "do it") with relevant: [], a proxy
  for false-injection measurement until the hand set exists.
- paraphrase: two vague Haiku-written queries per note that avoid its entities.

Every cue string passes through ccmem.redact.redact_text before it is written.

    uv run python -m ccmem.labels [--sets missed_recall ack paraphrase]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ccmem import llm
from ccmem.entities import GENERIC_HOSTS, Entity, EntityExtractor, EntityKind, Vocabulary
from ccmem.notes import CORPUS_FOLDERS, PROJECTS_ROOT, Note, load_corpus
from ccmem.paths import DATA_DIR
from ccmem.vocabulary import LOCAL
from ccmem.tool_events import TOOL_EVENT_CHARS, TOOL_EVENTS_IN_CUE, summarise_tool_use

LABELS_DIR = DATA_DIR / "labels"
PARAPHRASE_CACHE_DIR = DATA_DIR / "cache" / "paraphrase"

TODAY = datetime(2026, 11, 28, tzinfo=UTC)
TEST_WINDOW = timedelta(days=30)
TEST_START = TODAY - TEST_WINDOW

MAX_NOTE_DF = 5
MAX_SESSION_DF = 10
CUES_PER_NOTE = 5
PARAPHRASE_WORKERS = 3
PROMPT_CHARS = 2000
TOOL_TEXT_CHARS = 6000

GENERIC_FILES = frozenset({
    "index.html", "claude.md", "skill.md", "readme.md", "results.md", "plan.md", "spec.md",
    "agents.md", "memory.md", "package.json", "pyproject.toml", "main.py", "__init__.py",
    "process.py", "three.js", "settings.json", "config.json", "uv.lock", "report.md",
    "notes.md", "test.py", "app.py", "server.py", "index.ts", "index.js", "conftest.py",
    "requirements.txt", "dockerfile", "makefile", "output.json", "data.json",
})
GENERIC_PATHS = frozenset({"/dev/null", "dev/stg/prd", "~/src", "~/.claude", "/tmp"})

ACK_PROMPTS = frozenset({
    "yes", "y", "go", "ok", "okay", "continue", "do it", "done", "thanks", "thank you",
    "approve", "approved", "try now", "check now", "what next", "ok what next", "next",
    "go ahead", "proceed", "keep going", "sounds good", "great", "lgtm", "ship it",
})

_REMINDER_BLOCK = re.compile(
    r"<(system-reminder|ide_opened_file|ide_selection|ide_diagnostics)>.*?</\1>", re.DOTALL
)
_NON_HUMAN_PREFIXES = (
    "<", "Another Claude", "[Cross-session", "Base directory for this skill",
    "This session is being continued", "WORLD DIGEST", "[Request interrupted",
    "Caveat:", "[Image:",
)
_MEMORY_PATH = re.compile(
    r"projects/(" + "|".join(re.escape(f.split("/")[0]) for f in CORPUS_FOLDERS)
    + r")/memory/([\w.-]+\.md)"
)
_MEMORY_TEXT_MARKERS = ("Contents of /", "# Memory Index", "auto-memory, persists")


# ---------------------------------------------------------------- transcript parsing


@dataclass
class ToolEvent:
    timestamp: str
    summary: str
    text: str


@dataclass
class Turn:
    session_id: str
    timestamp: str
    prompt: str
    preceding_tool_events: list[ToolEvent]
    tool_events: list[ToolEvent] = field(default_factory=list)


@dataclass
class SessionScan:
    turns: list[Turn] = field(default_factory=list)
    notes_touched: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    note_writes: dict[str, str] = field(default_factory=dict)


def transcript_files(root: Path = PROJECTS_ROOT) -> tuple[list[Path], list[Path]]:
    main = sorted(root.glob("*/*.jsonl"))
    sub = sorted(root.glob("*/*/subagents/*.jsonl"))
    return main, sub


def is_human_prompt(record: dict) -> bool:
    origin = record.get("origin") or {}
    return origin.get("kind") == "human" and not record.get("isMeta")


def prompt_text(record: dict) -> str:
    content = record.get("message", {}).get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
    else:
        text = ""
    return _REMINDER_BLOCK.sub("", text).strip()


def is_cue_prompt(text: str) -> bool:
    if not text or text.startswith(_NON_HUMAN_PREFIXES) or text.startswith("/"):
        return False
    return not any(marker in text for marker in _MEMORY_TEXT_MARKERS)


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def scan_transcript(path: Path, scan: SessionScan, collect_turns: bool) -> None:
    """Add the file's human turns (when collect_turns) and memory-file touches to scan."""
    recent: list[ToolEvent] = []
    turn: Turn | None = None
    try:
        handle = path.open(encoding="utf-8")
    except OSError:
        return
    with handle:
        for line in handle:
            is_user = '"type":"user"' in line or '"type": "user"' in line
            if is_user and '"tool_result"' in line:
                continue
            if not is_user and '"tool_use"' not in line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            session_id = record.get("sessionId") or path.stem
            timestamp = record.get("timestamp", "")
            if record.get("type") == "user":
                if collect_turns:
                    if turn is not None:
                        scan.turns.append(turn)
                        turn = None
                    if is_human_prompt(record):
                        text = prompt_text(record)
                        turn = Turn(session_id, timestamp, text, list(recent[-TOOL_EVENTS_IN_CUE:]))
                continue
            if record.get("type") != "assistant":
                continue
            for block in record.get("message", {}).get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                name = block.get("name", "")
                tool_input = block.get("input") or {}
                text = "\n".join(_strings(tool_input))[:TOOL_TEXT_CHARS]
                touched = [f"{m.group(1)}/memory/{m.group(2)}" for m in _MEMORY_PATH.finditer(text)]
                for note_id in touched:
                    scan.notes_touched[note_id].add(session_id)
                    if name in ("Write", "Edit") and str(tool_input.get("file_path", "")).endswith(
                        note_id.rsplit("/", 1)[-1]
                    ):
                        first = scan.note_writes.get(note_id)
                        if first is None or timestamp < first:
                            scan.note_writes[note_id] = timestamp
                if not collect_turns or touched or "MEMORY.md" in text:
                    continue
                event = ToolEvent(timestamp, summarise_tool_use(name, tool_input), text)
                recent.append(event)
                if turn is not None:
                    turn.tool_events.append(event)
    if turn is not None:
        scan.turns.append(turn)


def scan_transcripts(root: Path = PROJECTS_ROOT) -> SessionScan:
    scan = SessionScan()
    main, sub = transcript_files(root)
    for path in main:
        scan_transcript(path, scan, collect_turns=True)
    for path in sub:
        scan_transcript(path, scan, collect_turns=False)
    return scan


# ---------------------------------------------------------------- entities


def corpus_extractor(notes: list[Note]) -> EntityExtractor:
    return EntityExtractor(Vocabulary.learn(n.body for n in notes))


def note_text(note: Note) -> str:
    return f"{note.name}\n{note.description}\n{note.body}"


def is_generic(entity: Entity, note_filenames: set[str]) -> bool:
    match entity.kind:
        case EntityKind.PERSON:
            return True
        case EntityKind.FILE:
            return (
                entity.value in GENERIC_FILES or entity.value in note_filenames
                or len(entity.value) < 6
            )
        case EntityKind.HOST:
            return entity.value in GENERIC_HOSTS
        case EntityKind.PATH:
            return (
                entity.value in GENERIC_PATHS or ".claude/projects" in entity.value
                or entity.value.endswith("/memory") or "/memory/" in entity.value
            )
    return False


def is_weak(entity: Entity) -> bool:
    """Weak entities identify a note only together with a second distinctive entity of
    the same note in the turn. Tickets, repo-qualified PRs, site codes and hostnames are
    strong on their own."""
    if entity.kind in (EntityKind.TICKET, EntityKind.SITE, EntityKind.HOST):
        return False
    return not (entity.kind == EntityKind.PR and not entity.value.startswith("#"))


@dataclass
class EntityIndex:
    """Distinctive entity -> notes that contain it."""

    notes_by_entity: dict[Entity, set[str]]
    weak: set[Entity]

    def notes_for(self, entities: Iterable[Entity]) -> dict[Entity, set[str]]:
        return {e: self.notes_by_entity[e] for e in entities if e in self.notes_by_entity}


def build_entity_index(
    notes: list[Note], extractor: EntityExtractor, max_note_df: int = MAX_NOTE_DF
) -> EntityIndex:
    filenames = {n.path.name.lower() for n in notes}
    by_entity: dict[Entity, set[str]] = defaultdict(set)
    for note in notes:
        for entity in extractor.extract(note_text(note)):
            if not is_generic(entity, filenames):
                by_entity[entity].add(note.id)
    distinctive = {e: ids for e, ids in by_entity.items() if len(ids) <= max_note_df}
    return EntityIndex(distinctive, {e for e in distinctive if is_weak(e)})


# ---------------------------------------------------------------- missed recall


@dataclass
class Candidate:
    session_id: str
    timestamp: str
    prompt: str
    tool_events: list[str]
    relevant: set[str]
    entities: set[Entity]
    mention: str


def _shingles(text: str, size: int = 8) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + size]) for i in range(max(0, len(words) - size + 1))}


def quotes_note(prompt: str, note: Note, threshold: float = 0.3) -> bool:
    """True when the prompt reproduces a large part of the note (a pasted memory)."""
    prompt_shingles = _shingles(prompt)
    if not prompt_shingles:
        return False
    note_shingles = _shingles(note.body)
    if not note_shingles:
        return False
    shared = len(prompt_shingles & note_shingles)
    return shared / min(len(note_shingles), len(prompt_shingles)) >= threshold


def turn_candidates(
    turn: Turn,
    index: EntityIndex,
    extractor: EntityExtractor,
    notes_touched: dict[str, set[str]],
    session_df: Counter[Entity],
    notes_by_id: dict[str, Note],
) -> list[Candidate]:
    """One candidate per event (prompt or tool call) that first mentions a note's
    distinctive entities in this turn."""
    events: list[tuple[str, str, list[str], str]] = [
        (turn.timestamp, turn.prompt, [e.summary for e in turn.preceding_tool_events], "prompt")
    ]
    prior = list(turn.preceding_tool_events)
    for event in turn.tool_events:
        events.append((event.timestamp, event.text, [e.summary for e in prior[-TOOL_EVENTS_IN_CUE:]], "tool"))
        prior.append(event)

    seen_by_note: dict[str, set[Entity]] = defaultdict(set)
    claimed: set[str] = set()
    candidates: list[Candidate] = []
    for timestamp, text, tool_summaries, mention in events:
        found = index.notes_for(extractor.extract(text))
        new_relevant: set[str] = set()
        matched: set[Entity] = set()
        for entity, note_ids in found.items():
            for note_id in note_ids:
                seen_by_note[note_id].add(entity)
        for entity, note_ids in found.items():
            for note_id in note_ids:
                if note_id in claimed or turn.session_id in notes_touched.get(note_id, set()):
                    continue
                seen = seen_by_note[note_id]
                quiet = [e for e in seen if session_df[e] <= MAX_SESSION_DF]
                strong = entity not in index.weak and session_df[entity] <= MAX_SESSION_DF
                if strong or (len(seen) >= 2 and quiet):
                    new_relevant.add(note_id)
                    matched.add(entity)
        new_relevant = {
            n for n in new_relevant if not quotes_note(turn.prompt, notes_by_id[n])
        }
        if not new_relevant:
            continue
        claimed |= new_relevant
        candidates.append(Candidate(
            turn.session_id, timestamp, turn.prompt[:PROMPT_CHARS], tool_summaries,
            new_relevant, matched, mention,
        ))
    return candidates


def _cue_key(prompt: str, tool_events: list[str]) -> str:
    normal = re.sub(r"\s+", " ", prompt.lower()).strip()[:160]
    return normal + "||" + "|".join(tool_events[-2:])


def select_candidates(candidates: list[Candidate], cap: int = CUES_PER_NOTE) -> list[Candidate]:
    """Deduplicate near-identical cues and keep at most `cap` per note, preferring cues
    from sessions not yet used for that note."""
    ordered = sorted(
        candidates,
        key=lambda c: hashlib.sha256(f"{c.session_id}{c.timestamp}{c.mention}".encode()).hexdigest(),
    )
    keys: set[str] = set()
    per_note: Counter[str] = Counter()
    sessions_by_note: dict[str, set[str]] = defaultdict(set)
    kept: list[Candidate] = []
    for prefer_new_session in (True, False):
        for candidate in ordered:
            key = _cue_key(candidate.prompt, candidate.tool_events)
            if key in keys:
                continue
            open_notes = [n for n in candidate.relevant if per_note[n] < cap]
            if not open_notes:
                continue
            if prefer_new_session and all(
                candidate.session_id in sessions_by_note[n] for n in open_notes
            ):
                continue
            keys.add(key)
            kept.append(candidate)
            for note_id in candidate.relevant:
                per_note[note_id] += 1
                sessions_by_note[note_id].add(candidate.session_id)
    return kept


def split_for(timestamp: str) -> str:
    return "test" if parse_time(timestamp) >= TEST_START else "train"


def parse_time(timestamp: str) -> datetime:
    value = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def session_entity_df(turns: list[Turn], extractor: EntityExtractor, index: EntityIndex) -> Counter[Entity]:
    sessions_by_entity: dict[Entity, set[str]] = defaultdict(set)
    for turn in turns:
        texts = [turn.prompt, *(e.text for e in turn.tool_events)]
        for text in texts:
            for entity in index.notes_for(extractor.extract(text)):
                sessions_by_entity[entity].add(turn.session_id)
    return Counter({e: len(s) for e, s in sessions_by_entity.items()})


def mine_missed_recall(
    notes: list[Note], scan: SessionScan, extractor: EntityExtractor
) -> list[Candidate]:
    index = build_entity_index(notes, extractor)
    notes_by_id = {n.id: n for n in notes}
    turns = [t for t in scan.turns if is_cue_prompt(t.prompt)]
    session_df = session_entity_df(turns, extractor, index)
    candidates: list[Candidate] = []
    for turn in turns:
        candidates.extend(
            turn_candidates(turn, index, extractor, scan.notes_touched, session_df, notes_by_id)
        )
    return select_candidates(candidates)


def mine_ack(scan: SessionScan) -> list[Turn]:
    seen: set[str] = set()
    kept: list[Turn] = []
    for turn in scan.turns:
        normal = re.sub(r"[^\w ]", "", turn.prompt.lower()).strip()
        if normal in ACK_PROMPTS and normal not in seen:
            seen.add(normal)
            kept.append(turn)
    return kept


# ---------------------------------------------------------------- paraphrase

PARAPHRASE_SCHEMA = {
    "type": "object",
    "properties": {
        "queries": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2}
    },
    "required": ["queries"],
}
PARAPHRASE_PROMPT = (
    "You write test queries for a search evaluation. The memory note is on stdin. Write 2 short, vague requests that " + LOCAL.user_label + " might type into a "
    "coding session months later, when this note would be the useful thing to remember. "
    "Describe the topic the way a person half-remembers it. Do not use any identifier from "
    "the note: no ticket ids, PR numbers, repo or service names, file paths, hostnames, site "
    "codes, product code names or people's names. Each request under 20 words."
)


def paraphrase_note(redacted_note: str) -> list[str]:
    """Two vague queries for one redacted note, from Haiku, cached by content hash."""
    digest = hashlib.sha256((PARAPHRASE_PROMPT + redacted_note).encode()).hexdigest()
    cache_path = PARAPHRASE_CACHE_DIR / f"{digest}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())["queries"]
    result = llm.run_structured(PARAPHRASE_PROMPT, redacted_note, PARAPHRASE_SCHEMA)
    queries = [str(q) for q in result["structured_output"]["queries"]]
    PARAPHRASE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"queries": queries, "cost_usd": result.get("total_cost_usd")}))
    return queries


def note_created(note: Note, note_writes: dict[str, str]) -> str:
    if note.id in note_writes:
        return note_writes[note.id]
    return datetime.fromtimestamp(note.path.stat().st_mtime, UTC).isoformat()


# ---------------------------------------------------------------- output


def redact(text: str) -> str:
    from ccmem.redact import redact_text

    return redact_text(text).text


def label_row(
    set_name: str, prompt: str, tool_events: list[str], relevant: Iterable[str],
    created: str, source_session: str | None, **extra: object,
) -> dict:
    cue = {"prompt": redact(prompt), "tool_events": [redact(e) for e in tool_events]}
    row_id = hashlib.sha256(
        json.dumps([set_name, cue, sorted(relevant), created], sort_keys=True).encode()
    ).hexdigest()[:12]
    split = split_for(created) if created else "train"
    return {
        "id": f"{set_name}-{row_id}", "set": set_name, "split": split, "cue": cue,
        "relevant": sorted(relevant), "created": created, "source_session": source_session,
        **extra,
    }


def write_rows(set_name: str, rows: list[dict]) -> Path:
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    path = LABELS_DIR / f"{set_name}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def build_missed_recall(notes: list[Note], scan: SessionScan, extractor: EntityExtractor) -> list[dict]:
    rows = []
    for candidate in mine_missed_recall(notes, scan, extractor):
        rows.append(label_row(
            "missed_recall", candidate.prompt, candidate.tool_events, candidate.relevant,
            candidate.timestamp, candidate.session_id,
            mention=candidate.mention,
            entities=sorted(redact(f"{e.kind.value}:{e.value}") for e in candidate.entities),
        ))
    return rows


def build_ack(scan: SessionScan) -> list[dict]:
    return [
        label_row("ack", t.prompt, [e.summary for e in t.preceding_tool_events], [], t.timestamp, t.session_id)
        for t in mine_ack(scan)
    ]


def build_paraphrase(notes: list[Note], note_writes: dict[str, str]) -> list[dict]:
    extractor = corpus_extractor(notes)
    filenames = {n.path.name.lower() for n in notes}

    def one(note: Note) -> list[dict]:
        try:
            queries = paraphrase_note(redact(note_text(note)))
        except (llm.LlmCallError, subprocess.TimeoutExpired) as error:
            print(f"paraphrase failed for {note.id}: {error}", file=sys.stderr)
            return []
        own = {e for e in extractor.extract(note_text(note)) if not is_generic(e, filenames)}
        created = note_created(note, note_writes)
        return [
            label_row(
                "paraphrase", q, [], [note.id], created, None,
                leaks_entity=bool(own & extractor.extract(q)),
            )
            for q in queries
        ]

    with ThreadPoolExecutor(max_workers=PARAPHRASE_WORKERS) as pool:
        return [row for rows in pool.map(one, notes) for row in rows]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sets", nargs="+", default=["missed_recall", "ack", "paraphrase"])
    args = parser.parse_args(argv)

    notes, failures = load_corpus()
    if failures:
        print(f"skipped {len(failures)} unparseable notes", file=sys.stderr)
    extractor = corpus_extractor(notes)
    scan = scan_transcripts()
    print(f"{len(notes)} notes, {len(scan.turns)} human turns", file=sys.stderr)

    builders = {
        "missed_recall": lambda: build_missed_recall(notes, scan, extractor),
        "ack": lambda: build_ack(scan),
        "paraphrase": lambda: build_paraphrase(notes, scan.note_writes),
    }
    for set_name in args.sets:
        rows = builders[set_name]()
        path = write_rows(set_name, rows)
        splits = Counter(r["split"] for r in rows)
        print(f"{set_name}: {len(rows)} rows ({dict(splits)}) -> {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
