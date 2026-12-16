"""Where session episodes are stored and how their index documents are named.

Kept apart from ccmem.episodes so the hook can name episode documents without loading the
extraction code.
"""

from __future__ import annotations

from pathlib import Path

from ccmem.paths import DATA_DIR

EPISODES_DIR = DATA_DIR / "episodes" / "sessions"
EPISODE_FOLDER = "episodes"
"""Folder name of episode documents in the notes index."""


def episode_path(session_id: str) -> Path:
    return EPISODES_DIR / f"{session_id}.json"


def episode_document_id(session_id: str, segment: int, part: int, chunk: int) -> str:
    return f"{EPISODE_FOLDER}/{session_id}/{segment}-{part}-{chunk}.md"


def session_id_of_document(note_id: str) -> str | None:
    """The session id of an episode document id, None for a memory note id."""
    parts = note_id.split("/")
    return parts[1] if len(parts) == 3 and parts[0] == EPISODE_FOLDER else None
