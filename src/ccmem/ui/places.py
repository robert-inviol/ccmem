"""Every file and folder the views read, in one place so tests can point them at a temp
directory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ccmem.status import StatusLocations


@dataclass(frozen=True)
class Places:
    status: StatusLocations
    data_dir: Path
    share_dir: Path
    """~/.local/share/ccmem: redaction backups and memory index backups."""
    vectors: Path

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def backups_dir(self) -> Path:
        return self.share_dir / "redaction-backups"

    @property
    def findings(self) -> Path:
        """Findings of the last bulk redaction scan (a dry run), one line per secret."""
        return self.data_dir / "redaction-findings.jsonl"

    @property
    def bulk_run(self) -> Path:
        """Output of the last bulk redaction apply: a summary object, then one line per
        changed file."""
        return self.data_dir / "apply-run.jsonl"
