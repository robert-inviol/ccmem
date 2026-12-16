"""Background jobs the hook asks for, each run as a systemd user unit.

The hook never runs slow work itself. It appends a request to the job's request file and
starts the job's unit:
- ccm-index: rebuild the search indexes, then ask for ccm-cards;
- ccm-cards: write note cards, check new notes for repeats and contradictions
  (ccmem.dedupe) and summary items for restatements (ccmem.restated);
- ccm-session-end@<session id>: scrub the ended session's transcript once it goes
  quiet, then ask for ccm-summarise;
- ccm-summarise@<session id>: summarise the session, judge the memory pasted into it,
  then ask for ccm-index.

A unit started while it runs is not started twice, so a job takes every waiting request
and, when done, takes the requests that came in meanwhile, until none are left. The units
and their resource limits are installed by scripts/install-job-units.sh, all in the
ccm-jobs slice; their output goes to the journal. A unit that cannot be started is an
error: it is logged as `job_start_failed` and raised.

With CCM_JOB_RUNNER=detached a job runs as a detached process instead, its stderr in
<state dir>/<unit>.err. The tests use it, since they run under a home of their own.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from enum import StrEnum
from pathlib import Path
from typing import Any

from ccmem.activity import Activity, append_jsonl, log_activity
from ccmem.paths import STATE_DIR

RUNNER_ENV = "CCM_JOB_RUNNER"
SYSTEMCTL_TIMEOUT_SECONDS = 10
INDEX_LOCK = STATE_DIR / "index-refresh.lock"
CARDS_LOCK = STATE_DIR / "cards.lock"
LOCK_WAIT_SECONDS = 900
"""How long a job waits for a by-hand index or card run holding the same lock."""


class Job(StrEnum):
    INDEX = "ccm-index"
    CARDS = "ccm-cards"
    SESSION_END = "ccm-session-end"
    SUMMARISE = "ccm-summarise"

    @property
    def per_session(self) -> bool:
        return self in (Job.SESSION_END, Job.SUMMARISE)

    def unit(self, session_id: str | None = None) -> str:
        if self.per_session != (session_id is not None):
            raise ValueError(f"{self.value}: a session id is "
                             f"{'required' if self.per_session else 'not taken'}")
        return f"{self.value}@{session_id}" if session_id else self.value


class Runner(StrEnum):
    SYSTEMD = "systemd"
    DETACHED = "detached"


class JobStartError(RuntimeError):
    pass


def jobs_dir() -> Path:
    return STATE_DIR / "jobs"


def request_file(unit: str) -> Path:
    return jobs_dir() / f"{unit}.requests"


def request(job: Job, payload: dict[str, Any], session_id: str | None = None) -> None:
    """Queue one request for the job and start its unit."""
    unit = job.unit(session_id)
    append_jsonl(request_file(unit), payload)
    start(job, unit, session_id)


def start(job: Job, unit: str, session_id: str | None) -> None:
    runner = Runner(os.environ.get(RUNNER_ENV, Runner.SYSTEMD))
    if runner is Runner.DETACHED:
        command = [sys.executable, "-m", "ccmem.jobs", job.value,
                   *([session_id] if session_id else [])]
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        with (STATE_DIR / f"{unit}.err").open("ab") as errors:
            subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=errors, start_new_session=True)
        return
    try:
        completed = subprocess.run(
            ["systemctl", "--user", "start", "--no-block", f"{unit}.service"],
            capture_output=True, text=True, timeout=SYSTEMCTL_TIMEOUT_SECONDS)
        error = completed.stderr.strip() if completed.returncode else None
    except (OSError, subprocess.TimeoutExpired) as failure:
        error = f"{type(failure).__name__}: {failure}"
    if error:
        log_activity(Activity.JOB_START_FAILED, unit=unit, error=error)
        raise JobStartError(f"could not start {unit}.service: {error} "
                            "(scripts/install-job-units.sh installs the units)")


def take(unit: str) -> list[dict[str, Any]]:
    """The requests waiting for the unit, removed from its request file. The file is
    renamed first, so a request appended meanwhile waits for the next take."""
    path = request_file(unit)
    taking = path.with_name(f"{path.name}.{os.getpid()}")
    try:
        path.rename(taking)
    except FileNotFoundError:
        return []
    try:
        return [json.loads(line) for line in taking.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    finally:
        taking.unlink()


def reasons(requests: list[dict[str, Any]]) -> str:
    return "; ".join(dict.fromkeys(str(r.get("reason") or "requested") for r in requests))


def run_cli(lock: Path, *args: str) -> int:
    """A ccm command under the lock that by-hand runs of it hold too."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.run(["flock", "--wait", str(LOCK_WAIT_SECONDS), str(lock),
                           sys.executable, "-m", "ccmem.cli", *args]).returncode


def run_index(requests: list[dict[str, Any]]) -> int:
    scope = "--all" if any(r.get("scope") == "--all" for r in requests) else "--notes"
    reason = reasons(requests)
    status = run_cli(INDEX_LOCK, "index", scope, "--reason", reason)
    request(Job.CARDS, {"reason": reason})
    return status


def run_cards(requests: list[dict[str, Any]]) -> int:
    return run_cli(CARDS_LOCK, "cards", "--reason", reasons(requests), "--check-notes")


def run_session_end(requests: list[dict[str, Any]]) -> int:
    from ccmem.hook import run_session_end_worker

    status = 0
    for waiting in requests:
        status |= run_session_end_worker(int(waiting["owner_pid"]), waiting["payload"])
    return status


def run_summarise(requests: list[dict[str, Any]]) -> int:
    transcript = requests[-1]["transcript"]
    return subprocess.run([sys.executable, "-m", "ccmem.episodes", "session", transcript,
                           "--refresh-index"]).returncode


RUNS = {Job.INDEX: run_index, Job.CARDS: run_cards, Job.SESSION_END: run_session_end,
        Job.SUMMARISE: run_summarise}


def main(argv: list[str]) -> int:
    """Run one job until its request file is empty; non-zero when any run failed."""
    job = Job(argv[0])
    session_id = argv[1] if len(argv) > 1 else None
    unit = job.unit(session_id)
    status = 0
    while waiting := take(unit):
        status |= RUNS[job](waiting)
    return 1 if status else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
