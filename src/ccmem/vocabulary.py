"""The words of one person's work: their name, teammates, repos, customer site codes,
GitHub orgs and ticket prefixes, read once from a local TOML file.

The file is `DATA_DIR/vocabulary.toml`, or the path in `CCM_VOCABULARY`; see
`vocabulary.example.toml`. A missing file is an empty vocabulary: a new user starts with
none, and ccmem still learns repo names and site codes from the notes it indexes. A file
that does not parse, holds an unknown key or a value of the wrong type fails loudly.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from ccmem.paths import DATA_DIR

VOCABULARY_PATH = Path(os.environ.get("CCM_VOCABULARY", DATA_DIR / "vocabulary.toml"))


class VocabularyError(ValueError):
    pass


@dataclass(frozen=True)
class LocalVocabulary:
    user_name: str | None = None
    """What the person using ccmem is called in prompts, reminders and reports."""
    people: tuple[str, ...] = ()
    """First names of teammates, matched as person entities."""
    repos: frozenset[str] = frozenset()
    sites: frozenset[str] = frozenset()
    """Customer site codes, matched as strong entities."""
    github_orgs: tuple[str, ...] = ()
    """Owners whose `owner/repo` names are repos, not paths."""
    ticket_prefixes: tuple[str, ...] = ()
    """Ticket-tracker prefixes, such as INV for INV-123."""
    repo_prefixes: tuple[str, ...] = ()
    """A word `<prefix>-name` seen twice in the notes is learned as a repo name."""
    everyday_hosts: frozenset[str] = frozenset()
    """Hosts that appear across unrelated work, so they never mark a note as specific."""
    corpus_folders: tuple[str, ...] = ()
    """Memory folders the evaluation corpus reads; empty means every memory folder."""

    @property
    def user_label(self) -> str:
        """The person in third-person text read by Claude or Haiku."""
        return self.user_name or "the user"

    @property
    def transcript_label(self) -> str:
        """The speaker tag of the person's lines in a transcript digest."""
        return (self.user_name or "user").upper()

    @property
    def reader(self) -> str:
        """The person in text shown to them."""
        return self.user_name or "you"

    @property
    def reader_possessive(self) -> str:
        """The person's possessive in text shown to them."""
        return f"{self.user_name}'s" if self.user_name else "your"


_LIST_FIELDS = ("people", "github_orgs", "ticket_prefixes", "repo_prefixes", "corpus_folders")
_SET_FIELDS = ("repos", "sites", "everyday_hosts")


def parse_vocabulary(text: str, source: str) -> LocalVocabulary:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise VocabularyError(f"vocabulary {source} does not parse: {error}") from error
    known = {"user_name", *_LIST_FIELDS, *_SET_FIELDS}
    unknown = sorted(set(data) - known)
    if unknown:
        raise VocabularyError(f"vocabulary {source} has unknown keys: {', '.join(unknown)}")
    user_name = data.get("user_name")
    if user_name is not None and not (isinstance(user_name, str) and user_name.strip()):
        raise VocabularyError(f"vocabulary {source}: user_name must be a non-empty string")
    values: dict[str, tuple[str, ...]] = {}
    for key in (*_LIST_FIELDS, *_SET_FIELDS):
        value = data.get(key, [])
        if not (isinstance(value, list) and all(isinstance(v, str) and v for v in value)):
            raise VocabularyError(f"vocabulary {source}: {key} must be a list of non-empty strings")
        values[key] = tuple(value)
    return LocalVocabulary(
        user_name=user_name,
        people=tuple(p.lower() for p in values["people"]),
        repos=frozenset(values["repos"]),
        sites=frozenset(values["sites"]),
        github_orgs=tuple(o.lower() for o in values["github_orgs"]),
        ticket_prefixes=tuple(p.upper() for p in values["ticket_prefixes"]),
        repo_prefixes=tuple(p.lower() for p in values["repo_prefixes"]),
        everyday_hosts=frozenset(h.lower() for h in values["everyday_hosts"]),
        corpus_folders=values["corpus_folders"],
    )


def load_vocabulary(path: Path = VOCABULARY_PATH) -> LocalVocabulary:
    """The vocabulary at path; an empty one when no file is there."""
    if not path.exists():
        return LocalVocabulary()
    return parse_vocabulary(path.read_text(encoding="utf-8"), str(path))


LOCAL = load_vocabulary()
