"""Scan and rewrite Claude Code files so no detected secret persists on disk.

    uv run python -m ccmem.redact_files scan  [--target transcripts|memory|aux|all]
    uv run python -m ccmem.redact_files apply [--target transcripts|memory|aux|all] [--backup-dir DIR]

`scan` is read only: it writes `redaction-findings.jsonl` and `redaction-report.md` to
the output directory and never writes a secret value. `apply` rewrites transcripts,
memory notes and aux files in place: files of running sessions and binary aux files are
skipped, originals are copied to the backup directory first, and each file is replaced
atomically after verification.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from ccmem.redact import Detection, Tier, detect, redact_text

DEFAULT_CLAUDE_HOME = Path.home() / ".claude"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_BACKUP_ROOT = Path.home() / ".local" / "share" / "ccmem" / "redaction-backups"
AUX_DIRS = ("file-history", "paste-cache", "shell-snapshots", "debug")
THINKING_TYPES = frozenset({"thinking", "redacted_thinking"})
UNTOUCHED_KEYS = frozenset({"signature"})
MAX_AUX_FILE_BYTES = 64 * 1024 * 1024


class TargetClass(StrEnum):
    TRANSCRIPT = "transcript"
    SUBAGENT = "subagent-transcript"
    OTHER_JSONL = "other-jsonl"
    MEMORY = "memory"
    AUX = "aux"


@dataclass(frozen=True)
class TargetFile:
    path: Path
    relative: str
    target_class: TargetClass
    session_id: str | None


# ------------------------------------------------------------------------- targets


def _session_id_for(projects: Path, path: Path) -> str | None:
    parts = path.relative_to(projects).parts
    if len(parts) == 2:
        return path.stem
    if len(parts) >= 3:
        return parts[1]
    return None


def _aux_session_id(base: Path, path: Path) -> str | None:
    """file-history keeps one folder per session; the other aux folders are not per session."""
    parts = path.relative_to(base).parts
    return parts[0] if base.name == "file-history" and len(parts) > 1 else None


def discover_targets(claude_home: Path, target: str) -> list[TargetFile]:
    projects = claude_home / "projects"
    found: list[TargetFile] = []

    def add(path: Path, target_class: TargetClass, session_id: str | None = None) -> None:
        found.append(
            TargetFile(path, str(path.relative_to(claude_home)), target_class, session_id)
        )

    if target in ("transcripts", "all") and projects.is_dir():
        for path in sorted(projects.rglob("*.jsonl")):
            if not path.is_file() or "memory" in path.relative_to(projects).parts[:2]:
                continue
            depth = len(path.relative_to(projects).parts)
            if depth == 2:
                target_class = TargetClass.TRANSCRIPT
            elif "subagents" in path.parts:
                target_class = TargetClass.SUBAGENT
            else:
                target_class = TargetClass.OTHER_JSONL
            add(path, target_class, _session_id_for(projects, path))
    if target in ("memory", "all") and projects.is_dir():
        for memory_dir in sorted(projects.glob("*/memory")):
            for path in sorted(memory_dir.rglob("*.md")):
                if path.is_file():
                    add(path, TargetClass.MEMORY)
    if target in ("aux", "all"):
        for name in AUX_DIRS:
            base = claude_home / name
            if base.is_dir():
                for path in sorted(base.rglob("*")):
                    if path.is_file() and not path.is_symlink():
                        add(path, TargetClass.AUX, _aux_session_id(base, path))
    return found


def _proc_start(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()[19]


def running_session_pids(claude_home: Path) -> dict[str, set[int]]:
    """Session id -> pids of the live processes whose session record names it."""
    owners: dict[str, set[int]] = {}
    for path in (claude_home / "sessions").glob("*.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        pid, session_id = record.get("pid"), record.get("sessionId")
        if not isinstance(pid, int) or not isinstance(session_id, str):
            continue
        started = _proc_start(pid)
        if started is None:
            continue
        recorded = record.get("procStart")
        if recorded is None or str(recorded) == started:
            owners.setdefault(session_id, set()).add(pid)
    return owners


def running_session_ids(claude_home: Path) -> set[str]:
    """Session ids whose recorded pid is alive and started when the session file says."""
    return set(running_session_pids(claude_home))


# ---------------------------------------------------------------------------- walk


def is_thinking_block(value: dict[str, Any]) -> bool:
    block_type = value.get("type")
    return isinstance(block_type, str) and block_type in THINKING_TYPES


def iter_strings(
    value: Any, path: str = "", in_thinking: bool = False
) -> Iterator[tuple[str, str, bool]]:
    """Yield (field path, string, inside a thinking block) for every string value."""
    if isinstance(value, str):
        yield path, value, in_thinking
    elif isinstance(value, dict):
        thinking = in_thinking or is_thinking_block(value)
        for key, item in value.items():
            if key in UNTOUCHED_KEYS:
                continue
            yield from iter_strings(item, f"{path}.{key}" if path else key, thinking)
    elif isinstance(value, list):
        for item in value:
            yield from iter_strings(item, f"{path}[]", in_thinking)


def redact_value(value: Any) -> tuple[Any, int]:
    """Redact every string in a parsed JSON value, leaving thinking blocks and signatures as is."""
    if isinstance(value, str):
        result = redact_text(value)
        return result.text, len(result.findings)
    if isinstance(value, dict):
        if is_thinking_block(value):
            return value, 0
        total = 0
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key in UNTOUCHED_KEYS:
                out[key] = item
                continue
            out[key], count = redact_value(item)
            total += count
        return (out, total) if total else (value, 0)
    if isinstance(value, list):
        total = 0
        items = []
        for item in value:
            new_item, count = redact_value(item)
            items.append(new_item)
            total += count
        return (items, total) if total else (value, 0)
    return value, 0


def dump_line(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("ascii")


# ---------------------------------------------------------------------------- scan


def masked_preview(value: str) -> str:
    """At most four leading characters, fewer for short values, then the length."""
    shown = min(4, len(value) // 4)
    return f"{value[:shown]}...({len(value)})"


def _finding_record(
    target: TargetFile,
    detection: Detection,
    line: int,
    field_path: str | None,
    in_thinking: bool,
    timestamp: str | None,
    session_id: str | None,
) -> dict[str, Any]:
    finding = detection.finding
    return {
        "file": target.relative,
        "target_class": target.target_class.value,
        "line": line,
        "rule_id": finding.rule_id,
        "tier": detection.tier.value,
        "hmac8": finding.hmac8,
        "length": len(detection.value),
        "preview": masked_preview(detection.value),
        "key": detection.key,
        "field": field_path,
        "in_thinking": in_thinking,
        "timestamp": timestamp,
        "session_id": session_id or target.session_id,
    }


@dataclass
class FileScan:
    relative: str
    target_class: str
    bytes: int = 0
    lines: int = 0
    unparsed_lines: int = 0
    skipped: str | None = None
    findings: list[dict[str, Any]] = field(default_factory=list)


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def scan_file(target: TargetFile) -> FileScan:
    scan = FileScan(target.relative, target.target_class.value)
    try:
        size = target.path.stat().st_size
        scan.bytes = size
        if target.target_class is TargetClass.AUX and size > MAX_AUX_FILE_BYTES:
            scan.skipped = "too large"
            return scan
        data = target.path.read_bytes()
    except OSError as error:
        scan.skipped = f"unreadable: {error.__class__.__name__}"
        return scan
    if target.path.suffix == ".jsonl":
        _scan_jsonl(target, data, scan)
    else:
        if b"\0" in data[:8192]:
            scan.skipped = "binary"
            return scan
        text = data.decode("utf-8", errors="replace")
        scan.lines = text.count("\n") + 1
        for detection in detect(text):
            scan.findings.append(
                _finding_record(
                    target, detection, _line_of(text, detection.finding.start),
                    None, False, None, None,
                )
            )
    return scan


def _scan_jsonl(target: TargetFile, data: bytes, scan: FileScan) -> None:
    seen: dict[str, list[Detection]] = {}
    for number, raw in enumerate(data.splitlines(), start=1):
        scan.lines = number
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except ValueError:
            scan.unparsed_lines += 1
            text = raw.decode("utf-8", errors="replace")
            for detection in detect(text):
                scan.findings.append(
                    _finding_record(target, detection, number, "<unparsed>", False, None, None)
                )
            continue
        timestamp = record.get("timestamp") if isinstance(record, dict) else None
        session_id = record.get("sessionId") if isinstance(record, dict) else None
        for field_path, text, in_thinking in iter_strings(record):
            detections = seen.get(text)
            if detections is None:
                detections = seen[text] = detect(text)
            for detection in detections:
                scan.findings.append(
                    _finding_record(
                        target, detection, number, field_path, in_thinking,
                        timestamp if isinstance(timestamp, str) else None,
                        session_id if isinstance(session_id, str) else None,
                    )
                )


def scan_targets(targets: list[TargetFile], workers: int) -> list[FileScan]:
    ordered = sorted(targets, key=lambda t: t.path.stat().st_size if t.path.exists() else 0, reverse=True)
    if workers <= 1:
        return [scan_file(t) for t in ordered]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(scan_file, ordered, chunksize=1))


# --------------------------------------------------------------------------- apply


class ApplyError(Exception):
    pass


class FileChangedWhileRedacting(ApplyError):
    """Something wrote to the file between its read and its replacement."""


@dataclass
class FileApply:
    """Outcome for one file. `residual_findings` counts secrets left outside thinking
    blocks after the rewrite, which are those on lines that are not valid JSON."""

    relative: str
    status: str
    redactions: int = 0
    changed_lines: int = 0
    residual_findings: int = 0


def _uuid_of(raw: bytes) -> Any:
    try:
        record = json.loads(raw)
    except ValueError:
        return None
    return record.get("uuid") if isinstance(record, dict) else None


def rewrite_jsonl(data: bytes) -> tuple[bytes, int, int]:
    """Redacted file bytes, redaction count, changed line count. Raises ApplyError on drift."""
    lines = data.splitlines(keepends=True)
    out: list[bytes] = []
    redactions = changed = 0
    for raw in lines:
        body = raw.rstrip(b"\r\n")
        ending = raw[len(body) :]
        if not body.strip():
            out.append(raw)
            continue
        try:
            record = json.loads(body)
        except ValueError:
            out.append(raw)
            continue
        new_record, count = redact_value(record)
        if not count:
            out.append(raw)
            continue
        new_body = dump_line(new_record)
        if json.loads(new_body) != new_record:
            raise ApplyError("re-serialised line does not round-trip")
        out.append(new_body + ending)
        redactions += count
        changed += 1
    new_data = b"".join(out)
    verify_jsonl(data, new_data)
    return new_data, redactions, changed


def verify_jsonl(old: bytes, new: bytes) -> None:
    old_lines, new_lines = old.splitlines(), new.splitlines()
    if len(old_lines) != len(new_lines):
        raise ApplyError("line count changed")
    for old_line, new_line in zip(old_lines, new_lines, strict=True):
        if old_line == new_line:
            continue
        try:
            json.loads(new_line)
        except ValueError as error:
            raise ApplyError("rewritten line does not parse") from error
        if _uuid_of(old_line) != _uuid_of(new_line):
            raise ApplyError("record uuid changed")


def _residual_secrets(target: TargetFile, data: bytes) -> int:
    scan = FileScan(target.relative, target.target_class.value)
    if target.path.suffix == ".jsonl":
        _scan_jsonl(target, data, scan)
    else:
        for detection in detect(data.decode("utf-8")):
            scan.findings.append(
                _finding_record(target, detection, 0, None, False, None, None)
            )
    return sum(
        1 for f in scan.findings if f["tier"] == Tier.SECRET.value and not f["in_thinking"]
    )


def _atomic_replace(path: Path, data: bytes, expected: os.stat_result) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".redact", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, expected.st_mode & 0o7777)
        current = path.stat()
        if (current.st_size, current.st_mtime_ns) != (expected.st_size, expected.st_mtime_ns):
            raise FileChangedWhileRedacting("file changed while it was being redacted")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def apply_file(target: TargetFile, backup_dir: Path) -> FileApply:
    before = target.path.stat()
    if target.target_class is TargetClass.AUX and before.st_size > MAX_AUX_FILE_BYTES:
        return FileApply(target.relative, "skipped: too large")
    data = target.path.read_bytes()
    if target.path.suffix != ".jsonl":
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return FileApply(target.relative, "skipped: not text")
    if target.path.suffix == ".jsonl":
        new_data, redactions, changed = rewrite_jsonl(data)
    else:
        text = data.decode("utf-8")
        result = redact_text(text)
        new_data = result.text.encode("utf-8")
        redactions = len(result.findings)
        changed = sum(1 for a, b in zip(text.splitlines(), result.text.splitlines()) if a != b)
    if new_data == data:
        return FileApply(target.relative, "unchanged")
    backup = backup_dir / target.relative
    backup.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    shutil.copy2(target.path, backup)
    _atomic_replace(target.path, new_data, before)
    return FileApply(
        target.relative, "redacted", redactions, changed, _residual_secrets(target, new_data)
    )


def apply_targets(
    targets: list[TargetFile], claude_home: Path, backup_dir: Path
) -> list[FileApply]:
    backup_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(backup_dir, 0o700)
    results: list[FileApply] = []
    for target in targets:
        if target.session_id and target.session_id in running_session_ids(claude_home):
            results.append(FileApply(target.relative, "skipped: running session"))
            continue
        results.append(apply_or_record_failure(target, backup_dir))
    return results


def apply_or_record_failure(target: TargetFile, backup_dir: Path) -> FileApply:
    """apply_file, with a failure on this one file recorded in its outcome."""
    try:
        return apply_file(target, backup_dir)
    except (ApplyError, OSError, UnicodeDecodeError) as error:
        return FileApply(target.relative, f"failed: {error}")


def session_targets(claude_home: Path, transcript: Path) -> list[TargetFile]:
    """A session's transcript and every JSONL file in its session folder (subagent and
    workflow transcripts), classified as discover_targets classifies them."""
    projects = claude_home / "projects"
    transcript.relative_to(projects)
    session_id = transcript.stem
    targets = [TargetFile(transcript, str(transcript.relative_to(claude_home)),
                          TargetClass.TRANSCRIPT, session_id)]
    session_dir = transcript.with_suffix("")
    if session_dir.is_dir():
        for path in sorted(session_dir.rglob("*.jsonl")):
            if path.is_file():
                target_class = (TargetClass.SUBAGENT if "subagents" in path.parts
                                else TargetClass.OTHER_JSONL)
                targets.append(TargetFile(path, str(path.relative_to(claude_home)),
                                          target_class, session_id))
    return targets


# ----------------------------------------------------------------------------- cli


def _write_findings(path: Path, scans: list[FileScan], running: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for scan in scans:
            for record in scan.findings:
                record["running_session"] = record.get("session_id") in running
                handle.write(json.dumps(record) + "\n")


def cmd_scan(args: argparse.Namespace) -> int:
    from ccmem.redact_report import gitleaks_crosscheck, render_report

    claude_home: Path = args.claude_home
    started = time.monotonic()
    running = running_session_ids(claude_home)
    targets = discover_targets(claude_home, args.target)
    scans = scan_targets(targets, args.workers)
    elapsed = time.monotonic() - started
    gitleaks = None
    if args.gitleaks:
        gitleaks = gitleaks_crosscheck(claude_home, targets, scans, args.target)
    out_dir: Path = args.out_dir
    _write_findings(out_dir / "redaction-findings.jsonl", scans, running)
    report = render_report(
        scans=scans,
        targets=targets,
        running=running,
        elapsed_seconds=elapsed,
        gitleaks=gitleaks,
        generated=datetime.now(UTC),
    )
    (out_dir / "redaction-report.md").write_text(report)
    total = sum(len(s.findings) for s in scans)
    print(f"scanned {len(targets)} files, {total} findings, report in {out_dir}")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    claude_home: Path = args.claude_home
    backup_dir: Path = args.backup_dir or DEFAULT_BACKUP_ROOT / datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%SZ"
    )
    targets = discover_targets(claude_home, args.target)
    results = apply_targets(targets, claude_home, backup_dir)
    summary: dict[str, int] = {}
    for result in results:
        key = result.status.split(":")[0]
        summary[key] = summary.get(key, 0) + 1
    print(json.dumps({"backup_dir": str(backup_dir), "files": summary}, indent=2))
    for result in results:
        if result.status != "unchanged":
            print(json.dumps(asdict(result)))
    residual = sum(r.residual_findings for r in results)
    if residual:
        print(f"{residual} secret findings remain outside thinking blocks (unparsed lines)")
    return 1 if any(r.status.startswith("failed") for r in results) else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ccmem.redact_files", description=__doc__)
    parser.add_argument("--claude-home", type=Path, default=DEFAULT_CLAUDE_HOME)
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan", help="dry run: report findings, change nothing")
    scan.add_argument("--target", choices=("transcripts", "memory", "aux", "all"), default="all")
    scan.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    scan.add_argument("--workers", type=int, default=3)
    scan.add_argument("--gitleaks", action=argparse.BooleanOptionalAction, default=True)
    scan.set_defaults(handler=cmd_scan)
    apply = commands.add_parser("apply", help="rewrite files in place with backups")
    apply.add_argument("--target", choices=("transcripts", "memory", "aux", "all"), default="all")
    apply.add_argument("--backup-dir", type=Path, default=None)
    apply.set_defaults(handler=cmd_apply)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
