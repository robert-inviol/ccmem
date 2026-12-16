"""ccmem's activity log: one JSON line per lifecycle step, in STATE_DIR/activity.jsonl.

Hooks, index builds, card runs, episode extraction, outcome judgement runs, memory checks
for duplicate and contradicting notes, the meaning service and its vector builds append to
it; the `mem` views read it.
Recall decisions have their own log (hook.SHADOW_LOG) and redaction runs theirs
(hook.REDACTION_LOG).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from ccmem.local_zone import LOCAL_ZONE

from ccmem.paths import STATE_DIR

ACTIVITY_LOG = STATE_DIR / "activity.jsonl"


class Activity(StrEnum):
    SESSION_START = "session_start"
    SESSION_END = "session_end"
    INDEX_REFRESH_STARTED = "index_refresh_started"
    INDEX_BUILT = "index_built"
    INDEX_FAILED = "index_failed"
    EXTRACTION = "extraction"
    CARDS_WRITTEN = "cards_written"
    MEANING_SERVICE_STARTED = "meaning_service_started"
    MEANING_SERVICE_STOPPED = "meaning_service_stopped"
    VECTORS_BUILT = "vectors_built"
    VECTORS_FAILED = "vectors_failed"
    OUTCOMES_JUDGED = "outcomes_judged"
    MEMORY_CHECKED = "memory_checked"
    MERGE_UNDONE = "merge_undone"
    NOTE_WRITTEN = "note_written"
    NO_TRANSCRIPT = "no_transcript"
    RESTATEMENTS_CHECKED = "restatements_checked"
    JOB_START_FAILED = "job_start_failed"
    REMINDER_SHOWN = "reminder_shown"
    REPEATS_COUNTED = "repeats_counted"


def local_now() -> str:
    return datetime.now(LOCAL_ZONE).isoformat(timespec="seconds")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one record as a single write, so concurrent writers never interleave lines."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def log_activity(activity: Activity, log: Path | None = None, **fields: Any) -> None:
    """Append one step to `log`, by default ACTIVITY_LOG."""
    append_jsonl(log or ACTIVITY_LOG, {"ts": local_now(), "activity": activity.value, **fields})


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every record in a JSON-lines log; a missing log reads as empty."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
