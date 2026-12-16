"""Dry-run report for the redactor, plus a gitleaks cross-check. Never renders a secret value."""

from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from importlib import resources
from ccmem.local_zone import LOCAL_ZONE
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ccmem.redact import hmac8

if TYPE_CHECKING:
    from ccmem.redact_files import FileScan, TargetFile

GITLEAKS = Path.home() / ".local" / "bin" / "gitleaks"
DISTINCT_ROWS = 300
SUSPECT_ROWS = 200
SAMPLES_PER_RULE = 6


# ------------------------------------------------------------------------ gitleaks


@dataclass
class GitleaksResult:
    ran: bool
    error: str | None = None
    total: int = 0
    by_rule: Counter[str] = field(default_factory=Counter)
    agreed: Counter[str] = field(default_factory=Counter)
    suspect_only: Counter[str] = field(default_factory=Counter)
    gitleaks_only: Counter[str] = field(default_factory=Counter)
    gitleaks_only_samples: dict[str, list[str]] = field(default_factory=dict)
    python_only: Counter[str] = field(default_factory=Counter)
    distinct_gitleaks_only: int = 0


def _masked(value: str) -> str:
    shown = min(4, len(value) // 4)
    return f"{value[:shown]}...({len(value)})"


def gitleaks_crosscheck(
    claude_home: Path, targets: list[TargetFile], scans: list[FileScan], target: str
) -> GitleaksResult:
    """Run gitleaks over the scanned roots and compare per (file, line) with the Python scan.

    gitleaks output is read from a pipe; each secret is reduced to its hmac8 and dropped.
    """
    if not GITLEAKS.exists():
        return GitleaksResult(ran=False, error=f"{GITLEAKS} not found")
    config = resources.files("ccmem").joinpath("gitleaks.toml")
    wanted = {t.relative for t in targets}
    roots = sorted({Path(t.relative).parts[0] for t in targets})
    python_lines: dict[tuple[str, int], str] = {}
    for scan in scans:
        for record in scan.findings:
            location = (record["file"], record["line"])
            if python_lines.get(location) != "secret":
                python_lines[location] = record["tier"]
    result = GitleaksResult(ran=True)
    gitleaks_lines: set[tuple[str, int]] = set()
    only_hmacs: set[str] = set()
    with resources.as_file(config) as config_path:
        for root in roots:
            command = [
                str(GITLEAKS), "dir", str(claude_home / root), "-c", str(config_path),
                "--no-banner", "--log-level", "error", "--report-format", "json",
                "--report-path", "-", "--max-target-megabytes", "256", "--exit-code", "0",
            ]
            completed = subprocess.run(command, capture_output=True, check=False)
            if completed.returncode != 0:
                result.error = f"gitleaks exited {completed.returncode} on {root}"
                continue
            for item in json.loads(completed.stdout or b"[]"):
                file_path = Path(item["File"])
                if not file_path.is_absolute():
                    file_path = claude_home / root / file_path
                relative = str(file_path.relative_to(claude_home))
                if relative not in wanted:
                    continue
                rule, line = item["RuleID"], int(item["StartLine"])
                secret = item.get("Secret") or ""
                result.total += 1
                result.by_rule[rule] += 1
                gitleaks_lines.add((relative, line))
                python_tier = python_lines.get((relative, line))
                if python_tier == "secret":
                    result.agreed[rule] += 1
                elif python_tier == "suspect":
                    result.suspect_only[rule] += 1
                else:
                    result.gitleaks_only[rule] += 1
                    only_hmacs.add(hmac8(secret))
                    samples = result.gitleaks_only_samples.setdefault(rule, [])
                    if len(samples) < SAMPLES_PER_RULE:
                        samples.append(f"`{relative}:{line}` {_masked(secret)}")
                item.clear()
            del completed
    result.distinct_gitleaks_only = len(only_hmacs)
    for scan in scans:
        for record in scan.findings:
            if record["tier"] == "secret" and (record["file"], record["line"]) not in gitleaks_lines:
                result.python_only[record["rule_id"]] += 1
    return result


# -------------------------------------------------------------------------- report


def _cell(value: Any) -> str:
    text = "-" if value is None or value == "" else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return lines


@dataclass
class _Distinct:
    rule_id: str
    hmac8: str
    occurrences: int = 0
    files: set[str] = field(default_factory=set)
    first: dict[str, Any] | None = None
    keys: Counter[str] = field(default_factory=Counter)
    preview: str = ""
    in_thinking: int = 0


def _first_key(record: dict[str, Any]) -> tuple[int, str, str, int]:
    timestamp = record.get("timestamp")
    return (0 if timestamp else 1, timestamp or "", record["file"], record["line"])


def _distinct(findings: list[dict[str, Any]]) -> list[_Distinct]:
    table: dict[tuple[str, str], _Distinct] = {}
    for record in findings:
        key = (record["rule_id"], record["hmac8"])
        entry = table.setdefault(key, _Distinct(record["rule_id"], record["hmac8"]))
        entry.occurrences += 1
        entry.files.add(record["file"])
        entry.in_thinking += bool(record["in_thinking"])
        if record.get("key"):
            entry.keys[record["key"]] += 1
        if entry.first is None or _first_key(record) < _first_key(entry.first):
            entry.first = record
            entry.preview = record["preview"]
    return sorted(table.values(), key=lambda d: (-d.occurrences, d.rule_id, d.hmac8))


def _where(record: dict[str, Any] | None) -> str:
    if record is None:
        return "-"
    return f"`{record['file']}:{record['line']}`"


def render_report(
    *,
    scans: list[FileScan],
    targets: list[TargetFile],
    running: set[str],
    elapsed_seconds: float,
    gitleaks: GitleaksResult | None,
    generated: datetime,
) -> str:
    findings = [record for scan in scans for record in scan.findings]
    secrets = [r for r in findings if r["tier"] == "secret"]
    suspects = [r for r in findings if r["tier"] == "suspect"]
    distinct_secrets = _distinct(secrets)
    distinct_suspects = _distinct(suspects)
    classes = sorted({scan.target_class for scan in scans})
    out: list[str] = []
    add = out.append

    add("# Redaction dry run")
    add("")
    local = generated.astimezone(LOCAL_ZONE)
    add(f"Generated {local:%Y-%m-%d %-I:%M %p} {local.tzname()}. Read only: nothing under `~/.claude` was changed.")
    add("No secret value appears in this report or in `redaction-findings.jsonl`. Each secret is")
    add("named by rule and hmac8; previews show at most the first 4 characters (fewer for short")
    add("values, a quarter of the length at most) and the length.")
    add("")

    add("## Summary")
    add("")
    by_class_files = Counter(scan.target_class for scan in scans)
    by_class_bytes: Counter[str] = Counter()
    for scan in scans:
        by_class_bytes[scan.target_class] += scan.bytes
    secret_by_class = Counter(r["target_class"] for r in secrets)
    suspect_by_class = Counter(r["target_class"] for r in suspects)
    rows = [
        [c, by_class_files[c], f"{by_class_bytes[c] / 1e6:,.1f}", secret_by_class[c], suspect_by_class[c]]
        for c in classes
    ]
    rows.append(
        ["**total**", len(scans), f"{sum(by_class_bytes.values()) / 1e6:,.1f}", len(secrets), len(suspects)]
    )
    out += _table(["target class", "files", "MB", "secret findings", "suspect findings"], rows)
    add("")
    thinking = [r for r in secrets if r["in_thinking"]]
    add(f"- Distinct secrets (by rule + hmac8): **{len(distinct_secrets)}**")
    add(f"- Distinct suspects: **{len(distinct_suspects)}** (reported, not redacted by default)")
    add(f"- Secret findings inside thinking blocks (left untouched by apply): **{len(thinking)}**")
    add(f"- Files with at least one secret finding: **{len({r['file'] for r in secrets})}**")
    add(f"- Unparsed JSONL lines (scanned as raw text, left untouched by apply): {sum(s.unparsed_lines for s in scans)}")
    skipped = Counter(scan.skipped for scan in scans if scan.skipped)
    add(f"- Files skipped: {dict(skipped) or 0}")
    add(f"- Python scan time: {elapsed_seconds:,.0f} s")
    add("")

    add("## Running sessions")
    add("")
    running_files = [t for t in targets if t.session_id and t.session_id in running]
    running_relative = {t.relative for t in running_files}
    running_findings = [r for r in secrets if r["file"] in running_relative]
    file_classes = dict(Counter(t.target_class.value for t in running_files))
    add(f"{len(running)} sessions are running now (pid alive, process start time matching")
    add(f"`~/.claude/sessions/*.json`). They own {len(running_files)} transcript files {file_classes},")
    add(f"{len({r['file'] for r in running_findings})} of them with {len(running_findings)} secret findings.")
    add("apply skips these files until the sessions end.")
    add("")
    for session_id in sorted(running):
        count = sum(1 for t in running_files if t.session_id == session_id)
        add(f"- `{session_id}`: {count} files")
    add("")

    add("## Secret findings by rule and target class")
    add("")
    by_rule: dict[str, Counter[str]] = defaultdict(Counter)
    for record in secrets:
        by_rule[record["rule_id"]][record["target_class"]] += 1
    distinct_by_rule = Counter(d.rule_id for d in distinct_secrets)
    rows = [
        [rule, sum(counts.values()), distinct_by_rule[rule]] + [counts[c] for c in classes]
        for rule, counts in sorted(by_rule.items(), key=lambda kv: -sum(kv[1].values()))
    ]
    out += _table(["rule", "findings", "distinct"] + classes, rows)
    add("")

    add("## Distinct secrets")
    add("")
    add(f"Sorted by occurrences; top {DISTINCT_ROWS} of {len(distinct_secrets)}. The full set is in")
    add("`redaction-findings.jsonl`. First seen is the earliest record timestamp, else the first file.")
    add("")
    rows = [
        [
            d.rule_id, f"`{d.hmac8}`", d.occurrences, len(d.files),
            (d.first or {}).get("timestamp"), _where(d.first), (d.first or {}).get("session_id"),
        ]
        for d in distinct_secrets[:DISTINCT_ROWS]
    ]
    out += _table(["rule", "hmac8", "count", "files", "first seen", "first location", "session"], rows)
    add("")

    add("## Suspects")
    add("")
    add(f"High-entropy tokens next to a key-like word. Not redacted by `redact_text` by default.")
    add(f"Top {SUSPECT_ROWS} of {len(distinct_suspects)} distinct, {len(suspects)} occurrences.")
    add("")
    rows = [
        [
            d.rule_id, f"`{d.hmac8}`", d.occurrences, _where(d.first),
            (d.first or {}).get("field"), d.preview,
        ]
        for d in distinct_suspects[:SUSPECT_ROWS]
    ]
    out += _table(["rule", "hmac8", "count", "first location", "field", "preview"], rows)
    add("")

    add("## False-positive review")
    add("")
    add("Top rules by findings, with the assignment keys they fired on and masked samples")
    add("(distinct values, most frequent first). Tune `src/ccmem/redact_allowlist.toml` or the")
    add("rule from these.")
    add("")
    by_rule_distinct: dict[str, list[_Distinct]] = defaultdict(list)
    for d in distinct_secrets:
        by_rule_distinct[d.rule_id].append(d)
    for rule, _counts in sorted(by_rule.items(), key=lambda kv: -sum(kv[1].values())):
        entries = by_rule_distinct[rule]
        add(f"### {rule}: {sum(_counts.values())} findings, {len(entries)} distinct")
        add("")
        keys: Counter[str] = Counter()
        for entry in entries:
            keys.update(entry.keys)
        if keys:
            add("Keys: " + ", ".join(f"`{k}` {n}" for k, n in keys.most_common(12)))
            add("")
        fields = Counter(r["field"] for r in secrets if r["rule_id"] == rule)
        add("Fields: " + ", ".join(f"`{f}` {n}" for f, n in fields.most_common(5)))
        add("")
        for entry in entries[:SAMPLES_PER_RULE]:
            key = next(iter(entry.keys), None)
            add(
                f"- `{entry.hmac8}` {entry.preview} x{entry.occurrences}"
                + (f" key `{key}`" if key else "")
                + f" at {_where(entry.first)}"
            )
        add("")

    add("## Findings in thinking blocks")
    add("")
    add("Thinking blocks carry a signature over their text, so apply leaves them as they are.")
    add("")
    thinking_rules = Counter(r["rule_id"] for r in thinking)
    out += _table(["rule", "findings"], [[k, v] for k, v in thinking_rules.most_common()]) if thinking_rules else ["None."]
    add("")

    add("## gitleaks cross-check")
    add("")
    if gitleaks is None:
        add("Not run.")
    elif not gitleaks.ran:
        add(f"Not run: {gitleaks.error}")
    else:
        add("gitleaks 8.30.1 with `src/ccmem/gitleaks.toml` (default rules plus cloud-credential rules) over the")
        add("same files, matched to the Python scan by file and line.")
        if gitleaks.error:
            add(f"Error: {gitleaks.error}")
        add("")
        rows = [
            [rule, n, gitleaks.agreed[rule], gitleaks.suspect_only[rule], gitleaks.gitleaks_only[rule]]
            for rule, n in gitleaks.by_rule.most_common()
        ]
        out += _table(["gitleaks rule", "findings", "Python secret on line", "Python suspect only", "gitleaks only"], rows)
        add("")
        add(f"Distinct gitleaks-only values: {gitleaks.distinct_gitleaks_only}. Samples:")
        add("")
        for rule, samples in sorted(gitleaks.gitleaks_only_samples.items(), key=lambda kv: -gitleaks.gitleaks_only[kv[0]]):
            add(f"- {rule}: " + "; ".join(samples))
        add("")
        add("Python secret findings on lines where gitleaks found nothing, by rule:")
        add("")
        out += _table(["rule", "findings"], [[k, v] for k, v in gitleaks.python_only.most_common()])
    add("")
    return "\n".join(out) + "\n"
