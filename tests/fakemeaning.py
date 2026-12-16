"""A meaning service with a fake embedding model, for tests: the real server, store and
search code, with vectors that only count concept words. Words in CONCEPTS map to a
concept, so "rollout sequence" and "deploy order" mean the same; every other word is
ignored, so a text with no concept word has a zero vector."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ccmem.meaning_service import MeaningServer, MeaningService, ServicePaths, serve

DIMENSION = 16
CONCEPTS = {
    "deploy": 0, "rollout": 0, "release": 0, "ship": 0,
    "order": 1, "sequence": 1,
    "weather": 2, "forecast": 2, "rain": 2,
    "heat": 3, "warm": 3, "temperature": 3,
}
_WORD = re.compile(r"[a-z]+")


def fake_vector(text: str) -> np.ndarray:
    vector = np.zeros(DIMENSION, dtype=np.float32)
    for word in _WORD.findall(text.lower()):
        if word in CONCEPTS:
            vector[CONCEPTS[word]] += 1.0
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


@dataclass
class FakeEmbedder:
    name: str = "fake-concepts"
    device: str = "cpu"
    dimension: int = DIMENSION
    passages: list[str] = field(default_factory=list)
    """Every passage text embedded, in order."""

    def embed_query(self, text: str) -> np.ndarray:
        return fake_vector(text)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        self.passages.extend(texts)
        return np.stack([fake_vector(t) for t in texts]) if texts else np.zeros(
            (0, DIMENSION), dtype=np.float32)


@dataclass
class RunningService:
    service: MeaningService
    server: MeaningServer
    stop: threading.Event

    def close(self) -> None:
        self.stop.set()
        self.server.shutdown()
        self.server.server_close()


def start_service(socket_path: Path, index: Path, store: Path, cards_dir: Path,
                  projects_root: Path, activity_log: Path, watch_seconds: float = 3600.0,
                  embedder: FakeEmbedder | None = None) -> RunningService:
    """Build the vectors, then serve them on socket_path in background threads."""
    service = MeaningService(
        embedder=embedder or FakeEmbedder(),
        paths=ServicePaths(index=index, store=store, cards_dir=cards_dir,
                           projects_root=projects_root, activity_log=activity_log))
    service.refresh("test start")
    server, stop, _ = serve(service, socket_path, watch_seconds)
    return RunningService(service=service, server=server, stop=stop)
