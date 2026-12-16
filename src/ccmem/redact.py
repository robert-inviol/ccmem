"""Secret detection and redaction for text that is about to persist on disk.

`redact_text` replaces each detected secret with `[REDACTED:<rule_id>:<hmac8>]`, where
`hmac8` is the first 8 hex digits of HMAC-SHA256 over the secret, keyed by a local key
outside the corpus. The same secret yields the same token everywhere, and redacting
already-redacted text is a no-op.

Rules come in two tiers. "secret" rules are redacted by default. "suspect" rules
(high-entropy tokens next to a key-like word) are only reported unless the caller asks
for them to be redacted too.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
import secrets
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from importlib import resources
from pathlib import Path

KEY_FILE_ENV = "CCM_HMAC_KEY_FILE"
DEFAULT_KEY_FILE = Path.home() / ".config" / "ccmem" / "hmac.key"
KEY_BYTES = 32

REDACTION_TOKEN = re.compile(r"\[REDACTED:[a-z0-9-]+:[0-9a-f]{8}\]")


class Tier(StrEnum):
    SECRET = "secret"
    SUSPECT = "suspect"


@dataclass(frozen=True)
class Finding:
    """One detected secret. `start` and `end` index the input text, not the output."""

    rule_id: str
    hmac8: str
    start: int
    end: int


@dataclass(frozen=True)
class Redaction:
    text: str
    findings: tuple[Finding, ...]


# ---------------------------------------------------------------------------- key


def key_file() -> Path:
    override = os.environ.get(KEY_FILE_ENV)
    return Path(override) if override else DEFAULT_KEY_FILE


@cache
def _load_key(path: Path) -> bytes:
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(path.parent, 0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(secrets.token_bytes(KEY_BYTES))
    key = path.read_bytes()
    if len(key) < KEY_BYTES:
        raise ValueError(f"HMAC key at {path} is shorter than {KEY_BYTES} bytes")
    return key


def hmac8(secret: str) -> str:
    """First 8 hex digits of HMAC-SHA256(secret) under the local key."""
    digest = hmac.new(_load_key(key_file()), secret.encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()[:8]


# ---------------------------------------------------------------------- allowlist


@dataclass(frozen=True)
class _AllowValue:
    allow_id: str
    pattern: re.Pattern[str]
    tiers: frozenset[Tier]


@dataclass(frozen=True)
class Allowlist:
    placeholders: frozenset[str]
    markers: tuple[str, ...]
    values: tuple[_AllowValue, ...]

    def allows(self, value: str, tier: Tier) -> bool:
        if value.lower() in self.placeholders:
            return True
        if any(marker in value for marker in self.markers):
            return True
        return any(
            tier in entry.tiers and entry.pattern.fullmatch(value) for entry in self.values
        )


@cache
def load_allowlist() -> Allowlist:
    raw = tomllib.loads(
        resources.files("ccmem").joinpath("redact_allowlist.toml").read_text("utf-8")
    )
    values = tuple(
        _AllowValue(
            allow_id=entry["id"],
            pattern=re.compile(entry["regex"], re.DOTALL),
            tiers=frozenset(Tier(t) for t in entry.get("applies_to", list(Tier))),
        )
        for entry in raw.get("values", [])
    )
    return Allowlist(
        placeholders=frozenset(p.lower() for p in raw.get("placeholders", [])),
        markers=tuple(raw.get("markers", [])),
        values=values,
    )


# -------------------------------------------------------------------------- rules


@dataclass(frozen=True)
class Rule:
    """A detector. `group` names the capture group holding the secret value.

    `keywords` gate the regex: the rule only runs when one of them occurs in the
    lower-cased text. `accept` sees the match and can veto it.
    """

    rule_id: str
    pattern: re.Pattern[str]
    keywords: tuple[str, ...]
    tier: Tier = Tier.SECRET
    group: str = "secret"
    accept: Callable[[re.Match[str]], bool] | None = None
    canonical: Callable[[str], str] | None = None


def _rule(
    rule_id: str,
    regex: str,
    keywords: tuple[str, ...],
    *,
    tier: Tier = Tier.SECRET,
    flags: int = 0,
    accept: Callable[[re.Match[str]], bool] | None = None,
    canonical: Callable[[str], str] | None = None,
) -> Rule:
    return Rule(
        rule_id=rule_id,
        pattern=re.compile(regex, flags),
        keywords=keywords,
        tier=tier,
        accept=accept,
        canonical=canonical,
    )


def shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for char in value:
        counts[char] = counts.get(char, 0) + 1
    length = len(value)
    return -sum(n / length * math.log2(n / length) for n in counts.values())


_PEM_NOISE = re.compile(r"\\[nr]|\s")


def _canonical_pem(value: str) -> str:
    return _PEM_NOISE.sub("", value)


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_SHELL_DIRECTORY_VARIABLES = frozenset({"PWD", "OLDPWD"})

_NON_SECRET_KEY_SUFFIX = re.compile(
    r"(?i)(?:_|-|\.)?(?:name|names|id|ids|path|file|ref|uri|url|env|type|length|len|"
    r"policy|prompt|field|header|scope|store|manager|provider|version|hash|count|"
    r"rotation|expiry|expires|expiration|label|kind|mode|enabled|required)$"
)


_KEY_CHAR = re.compile(r"[A-Za-z0-9_.\-]")


def full_key(match: re.Match[str]) -> str:
    """The `key` group extended backwards over identifier characters (`DB_` in `DB_PASSWORD`)."""
    start = match.start("key")
    text = match.string
    floor = max(0, start - 40)
    while start > floor and _KEY_CHAR.match(text, start - 1):
        start -= 1
    return text[start : match.end("key")]


_CAMEL_SEGMENT = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")


def looks_like_code(value: str) -> bool:
    """True for identifiers such as `settings.api_key`, `SecretStr` or `DB_PASS`.

    A digit-free identifier whose camel-case segments are all at least three letters
    reads as a name; random mixed-case strings break into short segments.
    """
    if not _IDENTIFIER.fullmatch(value) or any(c.isdigit() for c in value):
        return False
    if "." in value or "_" in value:
        return True
    return all(len(segment) >= 3 for segment in _CAMEL_SEGMENT.findall(value))


def _accept_assignment(match: re.Match[str]) -> bool:
    key_start = match.start("key")
    if match["key"][:3].lower() == "pwd" and key_start and match.string[key_start - 1].isalnum():
        return False
    key = full_key(match)
    if key in _SHELL_DIRECTORY_VARIABLES or key.upper().endswith("NOPASSWD"):
        return False
    if _NON_SECRET_KEY_SUFFIX.search(key):
        return False
    value = match["secret"]
    after = match.string[match.end() : match.end() + 1]
    if after == "(":
        return False
    if match["quote"]:
        return True
    return not looks_like_code(value)


# Characters that may end a secret value in prose, code, JSON or a shell line.
_END = r"""\s"'`\\,;<>(){}\[\]|"""

_SECRET_RULES: tuple[Rule, ...] = (
    _rule(
        "private-key",
        r"(?P<secret>-----BEGIN[ A-Z0-9_-]{0,100}PRIVATE KEY(?: BLOCK)?-----"
        r"[\s\S]{40,16384}?"
        r"-----END[ A-Z0-9_-]{0,100}PRIVATE KEY(?: BLOCK)?-----)",
        ("private key",),
        canonical=_canonical_pem,
    ),
    _rule(
        "anthropic-api-key",
        r"(?P<secret>\bsk-ant-[a-z0-9]{2,8}-[A-Za-z0-9_\-]{40,}|\bsk-ant-[A-Za-z0-9_\-]{32,})",
        ("sk-ant-",),
    ),
    _rule(
        "openai-api-key",
        r"(?P<secret>\bsk-(?:proj|svcacct|admin)-[A-Za-z0-9_\-]{40,}"
        r"|\bsk-[A-Za-z0-9]{20}T3BlbkFJ[A-Za-z0-9]{20})",
        ("sk-",),
    ),
    _rule(
        "github-token",
        r"(?P<secret>\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,255}\b"
        r"|\bgithub_pat_[A-Za-z0-9_]{60,255}\b)",
        ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"),
    ),
    _rule("gitlab-token", r"(?P<secret>\bglpat-[A-Za-z0-9_\-]{20,}\b)", ("glpat-",)),
    _rule(
        "slack-token",
        r"(?P<secret>\bxox[abeoprs]-(?:\d+-)?[0-9A-Za-z\-]{10,}\b)",
        ("xox",),
    ),
    _rule(
        "slack-webhook",
        r"(?P<secret>https://hooks\.slack\.com/(?:services|workflows|triggers)/[A-Za-z0-9+/_\-]{20,})",
        ("hooks.slack.com",),
    ),
    _rule(
        "teams-webhook",
        r"(?P<secret>https://[a-z0-9.\-]+\.webhook\.office\.com/webhookb2/[^\s\"'\\]{40,})",
        ("webhook.office.com",),
    ),
    _rule(
        "aws-access-key-id",
        r"(?P<secret>\b(?:AKIA|ASIA|ABIA|ACCA)[A-Z2-7]{16}\b)",
        ("akia", "asia", "abia", "acca"),
    ),
    _rule(
        "aws-secret-access-key",
        r"(?i)aws_?secret_?access_?key[\"'\\]{0,3}\s*[:=]\s*[\"'\\]{0,3}"
        r"(?P<secret>[A-Za-z0-9/+]{40})(?![A-Za-z0-9/+])",
        ("secret",),
    ),
    _rule("gcp-api-key", r"(?P<secret>\bAIza[0-9A-Za-z_\-]{35}\b)", ("aiza",)),
    _rule(
        "gcp-oauth-secret",
        r"(?P<secret>\bGOCSPX-[A-Za-z0-9_\-]{28}\b)",
        ("gocspx-",),
    ),
    _rule(
        "gcp-service-account-key",
        r"\"private_key_id\"\s*:\s*\"(?P<secret>[a-f0-9]{40})\"",
        ("private_key_id",),
    ),
    _rule(
        "stripe-key",
        r"(?P<secret>\b(?:sk|rk)_(?:test|live|prod)_[A-Za-z0-9]{10,99}\b)",
        ("sk_", "rk_"),
    ),
    _rule("npm-token", r"(?P<secret>\bnpm_[A-Za-z0-9]{36}\b)", ("npm_",)),
    _rule("pypi-token", r"(?P<secret>\bpypi-AgEIcHlwaS5vcmc[A-Za-z0-9_\-]{50,})", ("pypi-",)),
    _rule(
        "sendgrid-key",
        r"(?P<secret>\bSG\.[A-Za-z0-9_\-]{22}\.[A-Za-z0-9_\-]{43}\b)",
        ("sg.",),
    ),
    _rule("huggingface-token", r"(?P<secret>\bhf_[A-Za-z]{34}\b)", ("hf_",)),
    _rule("linear-api-key", r"(?P<secret>\blin_api_[A-Za-z0-9]{40}\b)", ("lin_api_",)),
    _rule("digitalocean-token", r"(?P<secret>\bdo[opr]_v1_[a-f0-9]{64}\b)", ("_v1_",)),
    _rule("databricks-token", r"(?P<secret>\bdapi[a-f0-9]{32}(?:-\d)?\b)", ("dapi",)),
    _rule("axiom-token", r"(?P<secret>\bxa[ap]t-[a-f0-9\-]{36}\b)", ("xaat-", "xapt-")),
    _rule(
        "age-secret-key",
        r"(?P<secret>\bAGE-SECRET-KEY-1[QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7L]{58}\b)",
        ("age-secret-key-",),
    ),
    _rule(
        "telegram-bot-token",
        r"(?P<secret>\b\d{8,10}:AA[A-Za-z0-9_\-]{33}\b)",
        (":aa",),
    ),
    _rule(
        "google-oauth-access-token",
        r"(?P<secret>\bya29\.[A-Za-z0-9_\-]{30,})",
        ("ya29.",),
    ),
    _rule(
        "azure-devops-pat",
        r"(?P<secret>\b[A-Za-z0-9]{52}AZDO[A-Za-z0-9]{4}\b|\b[A-Za-z0-9]{76}AZDO[A-Za-z0-9]{4}\b)",
        ("azdo",),
    ),
    _rule(
        "azure-ad-client-secret",
        r"(?<![A-Za-z0-9_~.\-])(?P<secret>[A-Za-z0-9_~.]{3}\dQ~[A-Za-z0-9_~.\-]{31,34})"
        r"(?![A-Za-z0-9_~.\-])",
        ("q~",),
    ),
    _rule(
        "azure-storage-account-key",
        r"(?i)AccountKey=(?P<secret>[A-Za-z0-9+/]{20,}={0,2})",
        ("accountkey=",),
    ),
    _rule(
        "azure-service-bus-key",
        r"(?i)SharedAccessKey=(?P<secret>[A-Za-z0-9+/]{20,}={0,2})",
        ("sharedaccesskey=",),
    ),
    _rule(
        "azure-sas-signature",
        r"(?<![A-Za-z0-9_])sig=(?P<secret>(?:[A-Za-z0-9+/=]|%[0-9A-Fa-f]{2}){20,})",
        ("sig=",),
    ),
    _rule(
        "azure-function-key",
        r"(?:[?&]code=|x-functions-key[\"'\\]{0,3}\s*[:=]\s*[\"'\\]{0,3})"
        r"(?P<secret>[A-Za-z0-9_\-]{40,}={0,2}|[A-Za-z0-9_\-]{20,}==)",
        ("code=", "x-functions-key"),
    ),
    _rule(
        "cloudflare-origin-ca-key",
        r"(?P<secret>\bv1\.0-[a-f0-9]{24}-[a-f0-9]{146}\b)",
        ("v1.0-",),
    ),
    _rule(
        "cloudflare-api-token",
        r"(?i)(?:cloudflare|\bcf)[A-Za-z0-9_.\-]{0,30}[\"'\\]{0,3}\s*(?:[:=]|\s+-[a-z]\s+|bearer)\s*"
        r"[\"'\\]{0,3}(?P<secret>[A-Za-z0-9_\-]{40})(?![A-Za-z0-9_\-])",
        ("cloudflare", "cf_", "cf-"),
    ),
    _rule(
        "cloudflare-global-api-key",
        r"(?i)(?:cloudflare|\bcf)[A-Za-z0-9_.\-]{0,30}[\"'\\]{0,3}\s*[:=]\s*[\"'\\]{0,3}"
        r"(?P<secret>[a-f0-9]{37})(?![A-Za-z0-9_\-])",
        ("cloudflare", "cf_", "cf-"),
    ),
    _rule(
        "jwt",
        r"(?P<secret>\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})",
        ("eyj",),
    ),
    _rule(
        "url-password",
        r"://(?P<user>[^\s:/@\"'\\]{1,128}):"
        r"(?P<secret>[^\s/@\"'\\]{3,256})@[A-Za-z0-9\[]",
        ("://",),
    ),
    _rule(
        "bearer-token",
        r"(?i)\bauthorization[\"'\\]{0,3}\s*[:=]\s*[\"'\\]{0,3}(?:bearer|basic|token)\s+"
        r"(?P<secret>[A-Za-z0-9_\-.~+/]{20,}={0,2})",
        ("authorization",),
    ),
    _rule(
        "cli-password",
        r"(?i)\b(?:sqlcmd|bcp|osql|isql|mysql|mysqldump|mysqladmin|mariadb|mssql-cli|"
        r"sqlpackage|az\s+login|az\s+ad\s+sp|invoke-sqlcmd|smbclient|sshpass)\b"
        r"[^\n]{0,400}?\s(?:-P|-p|--password|-password)(?:=|\s+|(?=[^\s\-]))"
        r"(?P<quote>[\"']?)(?P<secret>[^\s\"'\\$`|;&<>()]{3,256})(?P=quote)",
        ("sqlcmd", "bcp", "osql", "isql", "mysql", "mariadb", "mssql-cli", "sqlpackage",
         "az login", "az ad sp", "invoke-sqlcmd", "smbclient", "sshpass"),
        accept=lambda m: m["secret"][:1] != "-",
    ),
    _rule(
        "cli-secret-flag",
        r"(?<![A-Za-z0-9_\-])--(?:password|passwd|client-secret|account-key|"
        r"sas-token|api-key|apikey|token|auth-token|access-token|pat)"
        r"(?:=|[ \t]+)(?P<quote>[\"']?)(?P<secret>[^\s\"'\\$`|;&<>(){}\[\]]{6,512})(?P=quote)"
        r"(?![^\s\"'])",
        ("--password", "--passwd", "--client-secret", "--account-key",
         "--sas-token", "--api-key", "--apikey", "--token", "--auth-token",
         "--access-token", "--pat"),
        accept=lambda m: m["secret"][:1] != "-"
        and not looks_like_code(m["secret"]),
    ),
    _rule(
        "password-assignment",
        r"(?i)(?P<key>(?:password|passwd|pwd|passphrase|client_?secret|clientsecret|"
        r"secret_?key|secret|api_?key|apikey|access_?key|auth_?token|access_?token|"
        r"refresh_?token|private_?key|connection_?string)[A-Za-z0-9_.\-]{0,40})"
        r"[\"'\\]{0,3}[ \t]*(?:=|:=|=>|:)[ \t]*(?P<quote>\\?[\"'`]?)"
        r"(?P<secret>[^" + _END + r"]{4,512})",
        ("pass", "pwd", "secret", "key", "token", "connection"),
        accept=_accept_assignment,
    ),
)


_KEYWORD_CONTEXT = (
    r"(?i)(?<![a-z])(?:api_?key|apikey|key|keys|token|secret|password|passwd|pwd|"
    r"credential|credentials|auth|signature|sig|pat)(?![a-z])"
)

_SUSPECT_RULES: tuple[Rule, ...] = (
    _rule(
        "suspect-entropy",
        _KEYWORD_CONTEXT
        + r"[A-Za-z0-9_.\-]{0,30}[\"'\\]{0,3}[ \t]*(?:=|:|=>)[ \t]*[\"'\\]{0,3}"
        r"(?P<secret>[A-Za-z0-9+/_\-.~]{20,512}={0,2})(?![A-Za-z0-9+/_\-.~=])",
        ("key", "token", "secret", "passw", "pwd", "credential", "auth", "bearer",
         "signature", "sig", "pat"),
        tier=Tier.SUSPECT,
        accept=lambda m: _suspect_entropy_ok(m["secret"]),
    ),
)

SUSPECT_MIN_ENTROPY = 3.5


def _suspect_entropy_ok(value: str) -> bool:
    if sum(value.count(c) for c in "-_.") > 3 and not value.endswith("="):
        return False
    if not (any(c.isdigit() for c in value) and any(c.isalpha() for c in value)):
        return False
    if "/" in value and value.count("/") >= 2 and not value.endswith("="):
        return False
    return shannon_entropy(value) >= SUSPECT_MIN_ENTROPY


RULES: tuple[Rule, ...] = _SECRET_RULES + _SUSPECT_RULES

# Overlapping lookahead over every keyword, longest first, so one C-level pass reports
# each keyword occurrence (a shorter keyword is found as a substring of a longer one).
_KEYWORDS = sorted({k for rule in RULES for k in rule.keywords}, key=len, reverse=True)
_KEYWORD_SCAN = re.compile("(?=(" + "|".join(re.escape(k) for k in _KEYWORDS) + "))")


def _active_rules(lowered: str, include_suspects: bool) -> list[Rule]:
    present = {m.group(1) for m in _KEYWORD_SCAN.finditer(lowered)}
    if not present:
        return []
    return [
        rule
        for rule in RULES
        if (include_suspects or rule.tier is Tier.SECRET)
        and any(keyword in token for token in present for keyword in rule.keywords)
    ]


def rule_tier(rule_id: str) -> Tier:
    for rule in RULES:
        if rule.rule_id == rule_id:
            return rule.tier
    raise KeyError(rule_id)


# ----------------------------------------------------------------------- detection


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < s_end and s_start < end for s_start, s_end in spans)


@dataclass(frozen=True)
class Detection:
    """A finding plus what a reviewer needs to judge it. Holds the raw value: never persist it."""

    finding: Finding
    tier: Tier
    value: str
    key: str | None


def detect(text: str, *, include_suspects: bool = True) -> list[Detection]:
    """All non-overlapping detections in `text`, ordered by position.

    Rules run in priority order (specific provider patterns first, generic assignment
    patterns last, suspects after every secret rule); a later match that overlaps an
    earlier one or an existing redaction token is dropped.
    """
    if not text:
        return []
    lowered = text.lower()
    rules = _active_rules(lowered, include_suspects)
    if not rules:
        return []
    allowlist = load_allowlist()
    claimed: list[tuple[int, int]] = [m.span() for m in REDACTION_TOKEN.finditer(text)]
    found: list[Detection] = []
    for rule in rules:
        for match in rule.pattern.finditer(text):
            value = match[rule.group]
            start, end = match.span(rule.group)
            if _overlaps(start, end, claimed):
                continue
            if rule.accept is not None and not rule.accept(match):
                continue
            if allowlist.allows(value, rule.tier):
                continue
            canonical = rule.canonical(value) if rule.canonical else value
            key = full_key(match) if "key" in rule.pattern.groupindex else None
            found.append(
                Detection(
                    finding=Finding(rule.rule_id, hmac8(canonical), start, end),
                    tier=rule.tier,
                    value=value,
                    key=key,
                )
            )
            claimed.append((start, end))
    found.sort(key=lambda d: d.finding.start)
    return found


def find_secrets(text: str, *, include_suspects: bool = True) -> tuple[Finding, ...]:
    return tuple(d.finding for d in detect(text, include_suspects=include_suspects))


def token_for(finding: Finding) -> str:
    return f"[REDACTED:{finding.rule_id}:{finding.hmac8}]"


def redact_text(text: str, *, redact_suspects: bool = False) -> Redaction:
    """Replace every secret in `text` with its redaction token.

    Suspect findings are only redacted when `redact_suspects` is true; otherwise they
    are neither replaced nor returned.
    """
    findings = find_secrets(text, include_suspects=redact_suspects)
    if not findings:
        return Redaction(text=text, findings=())
    parts: list[str] = []
    cursor = 0
    for finding in findings:
        parts.append(text[cursor : finding.start])
        parts.append(token_for(finding))
        cursor = finding.end
    parts.append(text[cursor:])
    return Redaction(text="".join(parts), findings=findings)
