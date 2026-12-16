"""Locations of the memory folders, the indexes, caches and the hook state."""

from __future__ import annotations

import os
from pathlib import Path

PROJECTS_ROOT = Path.home() / ".claude" / "projects"
MEMORY_INDEX_FILENAME = "MEMORY.md"
STATE_DIR = Path.home() / ".local" / "state" / "ccmem"
"""Shadow-mode hook state and logs."""

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CCM_DATA_DIR", PROJECT_ROOT / "data"))
INDEX_PATH = Path(os.environ.get("CCM_INDEX", DATA_DIR / "index.sqlite"))
SHADOW_INDEX_PATH = Path(os.environ.get("CCM_SHADOW_INDEX", DATA_DIR / "shadow-index.sqlite"))
"""Lexical index over every memory folder, read by the shadow-mode hook."""
VECTORS_PATH = Path(os.environ.get("CCM_VECTORS", DATA_DIR / "meaning-vectors.sqlite"))
"""Meaning vectors of the units in the shadow index, written by the meaning service."""


def note_id_for(folder: str, filename: str) -> str:
    """Note id: the memory folder relative to PROJECTS_ROOT, then the filename."""
    return f"{folder}/{filename}"
