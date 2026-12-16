"""Haiku calls through the Claude Code CLI, with results cached on disk by input hash.

Every call runs `claude -p --no-session-persistence` with no tools, no settings and no
MCP servers, so no transcript is written and only the given text reaches the model.
Callers pass text that has already been through the redactor.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ccmem.paths import DATA_DIR

SUMMARY_CACHE = DATA_DIR / "cache" / "summaries"
SELECT_CACHE = DATA_DIR / "cache" / "llm_select"
CONCURRENCY = 8
CALL_TIMEOUT_SECONDS = 180

SUMMARY_PROMPT = (
    "You index memory notes for a coding agent. The note is on stdin. Return: summary, "
    "3-5 plain sentences describing the current state the note records (what is true now, "
    "what to do), not its history; entities, the concrete identifiers it mentions (ticket "
    "ids, PR numbers, repo names, file paths, hostnames, site codes, people, services); "
    "kind, one of rule (a standing instruction or preference), state (status of ongoing "
    "work or a system), reference (how something works or where it is), episode (a record "
    "of one past event)."
)
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "entities": {"type": "array", "items": {"type": "string"}},
        "kind": {"type": "string", "enum": ["rule", "state", "reference", "episode"]},
    },
    "required": ["summary", "entities", "kind"],
    "additionalProperties": False,
}

SELECT_PROMPT = (
    "You are selecting memories that will be useful to Claude Code as it processes a user's "
    "query. You will be given the user's query and a list of available memory files with "
    "their descriptions, both on stdin. Return the filenames of the memories that will "
    "clearly be useful as Claude Code processes the query (up to 5), using the filenames "
    "exactly as listed. Only include memories you are certain will be helpful based on "
    "their name and description. If you are unsure whether a memory is useful, leave it "
    "out. If no memory is clearly useful, return an empty list."
)
SELECT_SCHEMA = {
    "type": "object",
    "properties": {"selected": {"type": "array", "items": {"type": "string"}, "maxItems": 5}},
    "required": ["selected"],
    "additionalProperties": False,
}


class LlmCallError(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    cached: int = 0
    failed: int = 0
    input_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, result: dict) -> None:
        usage = result.get("usage") or {}
        self.calls += 1
        self.input_tokens += usage.get("input_tokens", 0)
        self.cache_creation_tokens += usage.get("cache_creation_input_tokens", 0)
        self.cache_read_tokens += usage.get("cache_read_input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
        self.cost_usd += result.get("total_cost_usd", 0.0)


def run_structured(system_prompt: str, stdin_text: str, schema: dict,
                   timeout: float = CALL_TIMEOUT_SECONDS) -> dict:
    """One Haiku call returning the raw CLI JSON result (structured_output, usage, cost)."""
    command = [
        "claude", "-p",
        "--model", "haiku",
        "--no-session-persistence",
        "--output-format", "json",
        "--json-schema", json.dumps(schema),
        "--tools", "",
        "--setting-sources", "",
        "--strict-mcp-config",
        "--system-prompt", system_prompt,
    ]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        command,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=DATA_DIR,
    )
    if completed.returncode != 0:
        raise LlmCallError(f"claude exited {completed.returncode}: {completed.stderr[-500:]}")
    result = json.loads(completed.stdout)
    if result.get("is_error") or not isinstance(result.get("structured_output"), dict):
        raise LlmCallError(f"no structured output: {result.get('subtype')} {str(result.get('result'))[:300]}")
    return result


def _cached_call(cache_dir: Path, key_text: str, system_prompt: str, stdin_text: str,
                 schema: dict, usage: Usage, lock: threading.Lock,
                 timeout: float = CALL_TIMEOUT_SECONDS) -> dict:
    """The structured output for this input, from cache or from Haiku (one retry)."""
    key = hashlib.sha256(
        json.dumps([system_prompt, schema, key_text], sort_keys=True).encode()
    ).hexdigest()
    cache_file = cache_dir / f"{key}.json"
    if cache_file.exists():
        with lock:
            usage.cached += 1
        return json.loads(cache_file.read_text())["structured_output"]
    last_error: Exception | None = None
    for _ in range(2):
        try:
            result = run_structured(system_prompt, stdin_text, schema, timeout)
            break
        except (LlmCallError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
            last_error = error
    else:
        with lock:
            usage.failed += 1
        raise LlmCallError(str(last_error))
    with lock:
        usage.add(result)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stored = {"structured_output": result["structured_output"], "usage": result.get("usage"),
              "total_cost_usd": result.get("total_cost_usd")}
    tmp = cache_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(stored))
    tmp.replace(cache_file)
    return result["structured_output"]


@dataclass(frozen=True)
class Summary:
    summary: str
    entities: list[str]
    kind: str


def summarise_many(texts: dict[str, str]) -> tuple[dict[str, Summary], dict[str, str], Usage]:
    """Summaries for {note_id: redacted note text}. Returns summaries, {note_id: error}, usage."""
    usage = Usage()
    lock = threading.Lock()
    summaries: dict[str, Summary] = {}
    errors: dict[str, str] = {}

    def work(item: tuple[str, str]) -> None:
        note_id, text = item
        try:
            out = _cached_call(SUMMARY_CACHE, text, SUMMARY_PROMPT, text, SUMMARY_SCHEMA, usage, lock)
            summaries[note_id] = Summary(out["summary"], list(out["entities"]), out["kind"])
        except LlmCallError as error:
            errors[note_id] = str(error)

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        list(pool.map(work, texts.items()))
    return summaries, errors, usage


select_usage = Usage()
_select_lock = threading.Lock()


def select_memories(redacted_cue: str, manifest: str) -> list[str]:
    """Filenames Haiku picks from the manifest for this cue (cached by cue and manifest)."""
    stdin_text = f"Query: {redacted_cue}\n\nAvailable memories:\n{manifest}"
    out = _cached_call(SELECT_CACHE, stdin_text, SELECT_PROMPT, stdin_text, SELECT_SCHEMA,
                       select_usage, _select_lock)
    return [str(s) for s in out["selected"]][:5]
