"""Parse Claude Code memory notes: YAML frontmatter, markdown body and [[links]]."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from ccmem.paths import MEMORY_INDEX_FILENAME, PROJECTS_ROOT, note_id_for
from ccmem.vocabulary import LOCAL

INDEX_FILENAME = MEMORY_INDEX_FILENAME

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_LINK = re.compile(r"\[\[([^\]\|#]+)(?:[#|][^\]]*)?\]\]")
_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Note:
    id: str
    folder: str
    path: Path
    name: str
    description: str
    kind: str
    as_of: str
    body: str
    links: tuple[str, ...]


class NoteParseError(ValueError):
    pass


def parse_note_text(text: str, folder: str, path: Path) -> Note:
    """Parse one note. A note without frontmatter takes its name from the
    filename and its description from its first heading."""
    frontmatter: dict = {}
    body = text
    match = _FRONTMATTER.match(text)
    if match:
        try:
            loaded = yaml.safe_load(match.group(1))
        except yaml.YAMLError:
            loaded = _lenient_frontmatter(match.group(1))
        if loaded is not None and not isinstance(loaded, dict):
            raise NoteParseError(f"{path}: frontmatter is not a mapping")
        frontmatter = loaded or {}
        body = text[match.end():]

    metadata = frontmatter.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    name = str(frontmatter.get("name") or path.stem.replace("_", "-"))
    description = str(frontmatter.get("description") or "")
    if not description:
        heading = _HEADING.search(body)
        description = heading.group(1) if heading else ""
    kind = str(metadata.get("type") or frontmatter.get("type") or "unknown")
    as_of = str(metadata.get("modified") or frontmatter.get("modified") or "")
    links = tuple(dict.fromkeys(m.group(1).strip() for m in _LINK.finditer(body)))
    return Note(
        id=note_id_for(folder, path.name),
        folder=folder,
        path=path,
        name=name,
        description=description,
        kind=kind,
        as_of=as_of,
        body=body.strip(),
        links=links,
    )


def _lenient_frontmatter(block: str) -> dict:
    """Read `key: value` lines from frontmatter that is not valid YAML (for example an
    unquoted description containing a colon). Indented keys go under `metadata`."""
    top: dict = {}
    metadata: dict = {}
    for line in block.splitlines():
        key_value = re.match(r"^(\s*)([A-Za-z_][\w-]*):\s?(.*)$", line)
        if not key_value:
            continue
        indent, key, value = key_value.groups()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        (metadata if indent else top)[key] = value
    if metadata:
        top["metadata"] = metadata
    return top


def memory_folders(root: Path = PROJECTS_ROOT) -> tuple[str, ...]:
    """Every `<project>/memory` folder under root that holds at least one note."""
    return tuple(
        f"{memory_dir.parent.name}/memory"
        for memory_dir in sorted(root.glob("*/memory"))
        if any(p.name != INDEX_FILENAME for p in memory_dir.glob("*.md"))
    )


CORPUS_FOLDERS: tuple[str, ...] = LOCAL.corpus_folders or memory_folders()
"""Memory folders of the evaluation corpus."""


def load_corpus(
    root: Path = PROJECTS_ROOT, folders: tuple[str, ...] = CORPUS_FOLDERS
) -> tuple[list[Note], list[tuple[Path, str]]]:
    """Read every note in the corpus folders. Returns notes and (path, error) failures."""
    notes: list[Note] = []
    failures: list[tuple[Path, str]] = []
    for folder in folders:
        for path in sorted((root / folder).glob("*.md")):
            if path.name == INDEX_FILENAME:
                continue
            try:
                notes.append(parse_note_text(path.read_text(encoding="utf-8"), folder, path))
            except (NoteParseError, UnicodeDecodeError) as error:
                failures.append((path, str(error)))
    return notes, failures
