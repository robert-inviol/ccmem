"""Regex entity extraction shared by notes and cues.

Entity kinds: ticket (ids with a prefix from the local vocabulary, like INV-123), pr (#NNN, and repo#NNN when a repo is named
just before it), repo, path, file (basename of a path or a bare filename), host,
site (customer site codes), ident (CamelCase class and type names), person.

Strong entities name one thing on their own: tickets, PRs, site codes, identifiers and
hostnames outside GENERIC_HOSTS. Weak entities (paths, files, repos, people, generic
hosts) are shared by many unrelated notes.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from ccmem.vocabulary import LOCAL


class EntityKind(StrEnum):
    TICKET = "ticket"
    PR = "pr"
    REPO = "repo"
    PATH = "path"
    FILE = "file"
    HOST = "host"
    SITE = "site"
    IDENT = "ident"
    PERSON = "person"


STRONG_KINDS: frozenset[EntityKind] = frozenset({
    EntityKind.TICKET, EntityKind.PR, EntityKind.SITE, EntityKind.HOST, EntityKind.IDENT,
})


@dataclass(frozen=True, order=True)
class Entity:
    kind: EntityKind
    value: str

    @property
    def strong(self) -> bool:
        if self.kind == EntityKind.HOST:
            return self.value not in GENERIC_HOSTS
        if self.kind == EntityKind.PR:
            # A bare #NNN names a different PR in every repo.
            return not self.value.startswith("#")
        return self.kind in STRONG_KINDS


GENERIC_HOSTS: frozenset[str] = frozenset({
    "github.com", "claude.ai", "claude.com", "dev.azure.com", "localhost",
    "azure.com", "anthropic.com", "microsoft.com", "portal.azure.com",
    "login.microsoftonline.com", "docs.anthropic.com", "google.com", "linear.app",
    "management.azure.com", "raw.githubusercontent.com", "api.github.com", "pypi.org",
    "npmjs.com", "www.npmjs.com", "learn.microsoft.com", "docs.github.com",
}) | LOCAL.everyday_hosts

GENERIC_IDENTS: frozenset[str] = frozenset({
    "GitHub", "GitLab", "PowerShell", "JavaScript", "TypeScript", "LinkedIn", "YouTube",
    "OpenAI", "WhatsApp", "SharePoint", "OneDrive", "PowerPoint", "DevOps", "MacBook",
    "PyTorch", "NumPy", "PagerDuty", "WiFi", "iPhone", "ChatGPT", "DeepSeek", "HubSpot",
    "TeamCity", "CloudFlare", "DuckDB", "SQLite", "PostHog", "MkDocs",
    # Claude Code tools and hook events: every session uses them.
    "AskUserQuestion", "SendMessage", "ListAgents", "ToolSearch", "TodoWrite", "TaskCreate",
    "TaskUpdate", "TaskStop", "WebFetch", "WebSearch", "NotebookEdit", "EnterPlanMode",
    "ExitPlanMode", "EnterWorktree", "ExitWorktree", "ScheduleWakeup", "CronCreate",
    "SessionStart", "SessionEnd", "UserPromptSubmit", "PreToolUse", "PostToolUse",
    "PreCompact", "SubagentStop",
    # Config keys and standard-library types.
    "MemoryMax", "MemoryHigh", "CPUQuota", "ReadOnly", "RestartSec", "StrictHostKeyChecking",
    "IntEnum", "StrEnum", "HashMap", "HashSet", "BTreeMap",
})

_GENERIC_IDENT_SUFFIX = re.compile(r"(?:Error|Exception|Warning)$")
"""Language and library exception names, shared by unrelated work."""

GENERIC_PATH_PREFIXES: tuple[str, ...] = ("/dev/", "/proc/", "/tmp", "/usr/", "/bin/", "/etc/")


PEOPLE: tuple[str, ...] = (
    *((LOCAL.user_name.lower(),) if LOCAL.user_name else ()), *LOCAL.people,
)

BASE_REPOS: frozenset[str] = LOCAL.repos

BASE_SITES: frozenset[str] = LOCAL.sites

_NOT_SITES: frozenset[str] = frozenset({
    "PR-INV", "YYYY-MM", "SSO-GATED", "RSA-OAEP", "JSON-RPC", "IMAGE-SPACE", "BIT-EXACT",
    "UTF-8", "SHA-256", "HMAC-SHA", "X-RAY", "CI-CD", "TODO-NOTE", "PH-NH", "P3735-PLE",
    "HTTP-GET", "HTTP-POST", "PKCE-S256",
})

_ORG_PREFIXES = (*LOCAL.github_orgs, "anthropics")

_NEVER = "(?!)"
"""A regex alternative that matches nothing, for an empty word list."""


def _alternatives(words: Iterable[str]) -> str:
    """A regex group of the words, longest first, that matches nothing when there are none."""
    ordered = sorted(words, key=len, reverse=True)
    return "(" + ("|".join(map(re.escape, ordered)) if ordered else _NEVER) + ")"


_TICKET = re.compile(r"\b" + _alternatives(LOCAL.ticket_prefixes) + r"-(\d{1,6})\b", re.IGNORECASE)
_PR = re.compile(
    r"(?:(?<![\w#&/])#(\d{2,5})(?![\w-])|\bPRs?\s+#?(\d{2,5})\b|/pull/(\d{2,5})\b)",
    re.IGNORECASE,
)
_GH_PR_COMMAND = re.compile(
    r"\bgh\s+pr\s+[a-z]+\s+#?(\d{1,5})\b[^\n|;&]*?(?:-R|--repo)[ =](?:[\w.-]+/)?([\w.-]+)"
)
"""`gh pr view 47 -R acme-co/acme_billing_api`: the repo follows the number."""
_ORG_REPO = re.compile(
    r"\b(?:" + "|".join(map(re.escape, _ORG_PREFIXES)) + r")/([A-Za-z0-9_.-]+)", re.IGNORECASE
)
_PREFIXED_REPO_WORD = re.compile(
    r"(?<![\w/.-])(" + _alternatives(LOCAL.repo_prefixes) + r"[-_][a-z0-9][a-z0-9_-]*[a-z0-9])\b",
    re.IGNORECASE,
)
_SITE = re.compile(r"\b([A-Z][A-Z0-9]{1,5}-[A-Z][A-Z0-9]{1,6})\b")
_HOST = re.compile(
    r"(?<![\w@/.-])((?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+"
    r"(?:com|bot|net|io|org|nz|ai|dev|app|cloud|au|sh))\b(?![\w-])",
    re.IGNORECASE,
)
_PATH = re.compile(
    r"(?<![\w:/.-])((?:~|\.{1,2})?/?[\w.@-]+(?:/[\w.@-]+)+/?)"
)
_FILE_EXTENSIONS = (
    "py|ts|tsx|js|mjs|jsx|yaml|yml|json|md|sh|rs|toml|sql|cs|bicep|ps1|tf|go|kt|html|css|"
    "ini|cfg|txt|csv|jsonl|ipynb|service|conf"
)
_FILE = re.compile(r"(?<![\w/.-])([\w.-]+\.(?:" + _FILE_EXTENSIONS + r"))\b", re.IGNORECASE)
_IDENT = re.compile(r"(?<![\w./-])([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)(?![\w-])")
_IDENT_MIN_CHARS = 6
_FILE_TAIL = re.compile(r"\.(?:" + _FILE_EXTENSIONS + r")$", re.IGNORECASE)
_PR_REPO_WINDOW = 60
_HOME_PREFIXES = (f"{Path.home()}/", "/home/vscode/", "/workspaces/")


def work_items(text: str) -> frozenset[str]:
    """The tickets (`INV-123`) and PR numbers (`#123`, without the repo) the text names."""
    tickets = {f"{m.group(1).upper()}-{int(m.group(2))}" for m in _TICKET.finditer(text)}
    prs = {f"#{int(next(g for g in m.groups() if g))}" for m in _PR.finditer(text)}
    return frozenset(tickets | prs)


def normalise_repo(name: str) -> str:
    name = name.lower().strip().rstrip(".")
    if name.endswith(".git"):
        name = name[: -len(".git")]
    return name.replace("_", "-")


def normalise_path(path: str) -> str:
    path = path.strip().rstrip(".,;:)")
    for prefix in _HOME_PREFIXES:
        if path.startswith(prefix):
            path = "~/" + path[len(prefix):]
            break
    if path.startswith("./"):
        path = path[2:]
    return path.rstrip("/")


@dataclass
class Vocabulary:
    """Repo and site names the extractor recognises in free text."""

    repos: set[str] = field(default_factory=lambda: set(BASE_REPOS))
    sites: set[str] = field(default_factory=lambda: set(BASE_SITES))

    @classmethod
    def learn(cls, texts: Iterable[str], min_count: int = 2) -> Vocabulary:
        """Base vocabulary plus org/repo names and site codes (ABC-DEF) seen in the
        texts, and names with a vocabulary repo prefix seen at least min_count times."""
        vocabulary = cls()
        repo_counts: Counter[str] = Counter()
        site_counts: Counter[str] = Counter()
        for text in texts:
            for match in _ORG_REPO.finditer(text):
                vocabulary.repos.add(normalise_repo(match.group(1)))
            for match in _PREFIXED_REPO_WORD.finditer(text):
                repo_counts[normalise_repo(match.group(1))] += 1
            for match in _SITE.finditer(text):
                site_counts[match.group(1)] += 1
        vocabulary.repos.update(r for r, n in repo_counts.items() if n >= min_count)
        vocabulary.sites.update(
            s for s in site_counts if _is_site_code(s)
        )
        return vocabulary

    def to_json(self) -> str:
        return json.dumps({"repos": sorted(self.repos), "sites": sorted(self.sites)})

    @classmethod
    def from_json(cls, text: str) -> Vocabulary:
        data = json.loads(text)
        return cls(repos=set(data["repos"]), sites=set(data["sites"]))


def _is_site_code(token: str) -> bool:
    if token in _NOT_SITES or token.startswith(tuple(f"{p}-" for p in LOCAL.ticket_prefixes)):
        return False
    return not token.endswith("-NNNN")


class EntityExtractor:
    def __init__(self, vocabulary: Vocabulary | None = None) -> None:
        self.vocabulary = vocabulary or Vocabulary()
        repos = sorted(self.vocabulary.repos, key=len, reverse=True)
        self._repo = re.compile(
            r"(?<![\w/.-])(" + ("|".join(_flexible(r) for r in repos) or _NEVER) + r")(?![\w-])",
            re.IGNORECASE,
        )
        self._site_vocab = re.compile(
            r"(?<![\w-])" + _alternatives(self.vocabulary.sites) + r"(?![\w-])", re.IGNORECASE
        )
        self._person = re.compile(r"\b" + _alternatives(PEOPLE) + r"\b", re.IGNORECASE)

    def extract(self, text: str) -> set[Entity]:
        found: set[Entity] = set()
        for match in _TICKET.finditer(text):
            found.add(Entity(EntityKind.TICKET, f"{match.group(1).upper()}-{int(match.group(2))}"))

        repo_spans: list[tuple[int, str]] = []
        for match in _ORG_REPO.finditer(text):
            repo = normalise_repo(match.group(1))
            found.add(Entity(EntityKind.REPO, repo))
            repo_spans.append((match.end(), repo))
        for match in self._repo.finditer(text):
            repo = normalise_repo(match.group(1))
            found.add(Entity(EntityKind.REPO, repo))
            repo_spans.append((match.end(), repo))
        repo_spans.sort()

        for match in _PR.finditer(text):
            number = next(g for g in match.groups() if g)
            found.add(Entity(EntityKind.PR, f"#{int(number)}"))
            repo = _nearest_repo_before(repo_spans, match.start())
            if repo:
                found.add(Entity(EntityKind.PR, f"{repo}#{int(number)}"))

        for match in _GH_PR_COMMAND.finditer(text):
            repo = normalise_repo(match.group(2))
            found.add(Entity(EntityKind.PR, f"{repo}#{int(match.group(1))}"))

        for match in _SITE.finditer(text):
            if _is_site_code(match.group(1)) and match.group(1) in self.vocabulary.sites:
                found.add(Entity(EntityKind.SITE, match.group(1)))
        for match in self._site_vocab.finditer(text):
            found.add(Entity(EntityKind.SITE, match.group(1).upper()))

        for match in _HOST.finditer(text):
            host = match.group(1).lower()
            if not _FILE_TAIL.search(host):
                found.add(Entity(EntityKind.HOST, host))

        for match in _PATH.finditer(text):
            start = match.start()
            if text[max(0, start - 3):start].endswith("://"):
                continue
            path = normalise_path(match.group(1))
            if _looks_like_path(path, self.vocabulary):
                found.add(Entity(EntityKind.PATH, path))
                tail = path.rsplit("/", 1)[-1]
                if _FILE_TAIL.search(tail):
                    found.add(Entity(EntityKind.FILE, tail.lower()))
        for match in _FILE.finditer(text):
            found.add(Entity(EntityKind.FILE, match.group(1).lower()))

        for match in _IDENT.finditer(text):
            ident = match.group(1)
            if (len(ident) >= _IDENT_MIN_CHARS and ident not in GENERIC_IDENTS
                    and not _GENERIC_IDENT_SUFFIX.search(ident)):
                found.add(Entity(EntityKind.IDENT, ident))

        for match in self._person.finditer(text):
            found.add(Entity(EntityKind.PERSON, match.group(1).lower()))
        return found


def _flexible(repo: str) -> str:
    """Regex for a repo name that accepts '-' or '_' between words."""
    return "[-_]".join(re.escape(part) for part in repo.split("-"))


def _nearest_repo_before(repo_spans: list[tuple[int, str]], position: int) -> str | None:
    best: str | None = None
    for end, repo in repo_spans:
        if end > position:
            break
        if position - end <= _PR_REPO_WINDOW:
            best = repo
    return best


def _looks_like_path(path: str, vocabulary: Vocabulary) -> bool:
    """Reject org/repo pairs, dates and fractions that the path regex also matches."""
    if path.startswith(GENERIC_PATH_PREFIXES):
        return False
    if path.startswith(("~", "/")):
        return path.count("/") >= 1 and len(path) > 2
    segments = path.split("/")
    if len(segments) < 2 or not all(segments):
        return False
    if segments[0].lower() in _ORG_PREFIXES and len(segments) == 2:
        return False
    if all(re.fullmatch(r"[\d.:]+", s) for s in segments):
        return False
    has_file = bool(_FILE_TAIL.search(segments[-1]))
    return has_file or len(segments) >= 3 or any("." in s or "_" in s for s in segments)


def path_matches(cue_path: str, note_path: str) -> bool:
    """True when one path is a prefix or a suffix of the other at a segment boundary,
    with at least two shared segments."""
    a, b = cue_path.strip("/~").split("/"), note_path.strip("/~").split("/")
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) < 2:
        return False
    n = len(shorter)
    return longer[:n] == shorter or longer[-n:] == shorter
