"""The resident meaning-search service: holds the embedding model and the unit vectors in
memory and answers requests on a unix socket (protocol in ccmem.meaning).

    .venv/bin/python -m ccmem.meaning_service

Runs as the systemd user unit installed by scripts/install-meaning-service.sh. At start it
loads the model and the stored vectors, then opens the socket (mode 0600). A watcher brings
the vectors in line with the notes index and the note cards whenever either changes,
embedding only new or changed units; a "refresh" request does the same at once. Every
start, stop and vector build is logged to the activity log.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socketserver
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ccmem.activity import ACTIVITY_LOG, Activity, local_now, log_activity
from ccmem.cards import CARDS_DIR
from ccmem.meaning import SEARCH_DOCUMENTS, hit_json, socket_path
from ccmem.paths import PROJECTS_ROOT, SHADOW_INDEX_PATH, VECTORS_PATH
from ccmem.vectors import VectorBuild, VectorTable, build_vectors, index_units

WATCH_SECONDS = 5.0
LATENCY_SAMPLES = 200
MAX_REQUEST_BYTES = 64 * 1024
MAX_SEARCH_DOCUMENTS = 200


class Embedder(Protocol):
    name: str
    device: str
    dimension: int

    def embed_query(self, text: str) -> np.ndarray: ...

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...


class ModelEmbedder:
    """bge-small-en-v1.5 through sentence-transformers, on the GPU when there is one."""

    def __init__(self) -> None:
        from ccmem.embedding import MODEL_SPECS, load_model
        from ccmem.types import EmbeddingModel

        self.model = EmbeddingModel.BGE_SMALL
        self.name = self.model.value
        self.dimension = MODEL_SPECS[self.model].dimension
        self.device = str(load_model(self.model).device)

    def embed_query(self, text: str) -> np.ndarray:
        from ccmem.embedding import embed_query

        return embed_query(self.model, text)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        from ccmem.embedding import embed_passages

        return embed_passages(self.model, texts)


@dataclass(frozen=True)
class ServicePaths:
    index: Path = SHADOW_INDEX_PATH
    store: Path = VECTORS_PATH
    cards_dir: Path = CARDS_DIR
    projects_root: Path = PROJECTS_ROOT
    activity_log: Path = ACTIVITY_LOG


def mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


@dataclass
class MeaningService:
    """The model, the vectors and the request handling, without the socket."""

    embedder: Embedder
    paths: ServicePaths
    table: VectorTable | None = None
    started: str = field(default_factory=local_now)
    reloaded: str | None = None
    last_build: VectorBuild | None = None
    last_error: str | None = None
    signature: tuple[int, int] | None = None
    model_lock: threading.Lock = field(default_factory=threading.Lock)
    refresh_lock: threading.Lock = field(default_factory=threading.Lock)
    latencies: deque[float] = field(default_factory=lambda: deque(maxlen=LATENCY_SAMPLES))

    def load_stored(self) -> None:
        if self.paths.store.is_file():
            self.table = VectorTable.load(self.paths.store, self.embedder.dimension)

    def current_signature(self) -> tuple[int, int]:
        return mtime_ns(self.paths.index), mtime_ns(self.paths.cards_dir)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        with self.model_lock:
            return self.embedder.embed_passages(texts)

    def refresh(self, reason: str, force: bool = False) -> dict[str, Any]:
        """Bring the vectors in line with the index and cards when either changed since the
        last refresh (always with force), then load them. Logs the build or its failure."""
        with self.refresh_lock:
            signature = self.current_signature()
            if signature == self.signature and not force:
                return {"changed": False}
            if not self.paths.index.is_file():
                raise FileNotFoundError(f"no notes index at {self.paths.index}")
            try:
                units = index_units(self.paths.index, self.paths.cards_dir,
                                    self.paths.projects_root)
                run = build_vectors(units, self.paths.store, self.embedder.name,
                                    self.embed_batch)
                self.table = VectorTable.load(self.paths.store, self.embedder.dimension)
            except Exception as error:
                self.last_error = f"{type(error).__name__}: {error}"
                log_activity(Activity.VECTORS_FAILED, log=self.paths.activity_log,
                             reason=reason, error=self.last_error)
                raise
            first = self.last_build is None
            self.signature, self.last_build, self.last_error = signature, run, None
            self.reloaded = local_now()
            if run.embedded or run.removed or first or force:
                log_activity(Activity.VECTORS_BUILT, log=self.paths.activity_log,
                             reason=reason, **asdict(run))
            return {"changed": True, **asdict(run)}

    def search(self, text: str, k: int) -> dict[str, Any]:
        if self.table is None or not self.table.doc_ids:
            raise RuntimeError("no vectors loaded yet")
        started = time.perf_counter()
        with self.model_lock:
            query = self.embedder.embed_query(text)
        hits = self.table.search(query, k)
        ms = round((time.perf_counter() - started) * 1000, 2)
        self.latencies.append(ms)
        return {"ms": ms, "hits": [hit_json(h) for h in hits]}

    def ping(self) -> dict[str, Any]:
        latencies = list(self.latencies)
        return {
            "pid": os.getpid(),
            "model": self.embedder.name,
            "device": self.embedder.device,
            "vectors": len(self.table.doc_ids) if self.table else 0,
            "documents": self.table.documents if self.table else 0,
            "started": self.started,
            "reloaded": self.reloaded,
            "last_build": asdict(self.last_build) if self.last_build else None,
            "last_error": self.last_error,
            "searches": len(latencies),
            "search_ms_typical": round(statistics.median(latencies), 2) if latencies else None,
        }

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        match request.get("op"):
            case "ping":
                return self.ping()
            case "search":
                text = request.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("search needs non-empty text")
                k = min(int(request.get("k") or SEARCH_DOCUMENTS), MAX_SEARCH_DOCUMENTS)
                return self.search(text, k)
            case "refresh":
                return self.refresh(str(request.get("reason") or "requested"),
                                    force=bool(request.get("force")))
            case other:
                raise ValueError(f"unknown op {other!r}")

    def answer_line(self, line: bytes) -> bytes:
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise TypeError("request is not a JSON object")
            reply = {"ok": True, **self.answer(request)}
        except Exception as error:  # noqa: BLE001 - every failure becomes an error reply
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        return (json.dumps(reply) + "\n").encode("utf-8")


class _Handler(socketserver.StreamRequestHandler):
    server: MeaningServer

    def handle(self) -> None:
        line = self.rfile.readline(MAX_REQUEST_BYTES)
        if line:
            self.wfile.write(self.server.service.answer_line(line))


class MeaningServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path: Path, service: MeaningService) -> None:
        self.service = service
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        previous = os.umask(0o177)
        try:
            super().__init__(str(path), _Handler)
        finally:
            os.umask(previous)
        os.chmod(path, 0o600)
        self.path = path

    def server_close(self) -> None:
        super().server_close()
        self.path.unlink(missing_ok=True)


def watch(service: MeaningService, stop: threading.Event, seconds: float = WATCH_SECONDS
          ) -> None:
    """Refresh the vectors whenever the index or cards change, until stop is set. A failed
    refresh is logged by refresh and tried again on the next change."""
    reason = "service start"
    while not stop.is_set():
        try:
            service.refresh(reason)
        except Exception:  # noqa: BLE001 - refresh has logged it
            service.signature = service.current_signature()
        reason = "index or cards changed"
        stop.wait(seconds)


def serve(service: MeaningService, path: Path, watch_seconds: float = WATCH_SECONDS
          ) -> tuple[MeaningServer, threading.Event, list[threading.Thread]]:
    """Open the socket and start serving and watching in background threads."""
    server = MeaningServer(path, service)
    stop = threading.Event()
    threads = [threading.Thread(target=server.serve_forever, name="meaning-serve", daemon=True),
               threading.Thread(target=watch, args=(service, stop, watch_seconds),
                                name="meaning-watch", daemon=True)]
    for thread in threads:
        thread.start()
    return server, stop, threads


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--socket", type=Path, default=None)
    args = parser.parse_args(argv)
    path = args.socket or socket_path()
    started = time.perf_counter()
    service = MeaningService(embedder=ModelEmbedder(), paths=ServicePaths())
    service.load_stored()
    server, stop, _ = serve(service, path)
    log_activity(Activity.MEANING_SERVICE_STARTED, pid=os.getpid(), model=service.embedder.name,
                 device=service.embedder.device,
                 vectors=len(service.table.doc_ids) if service.table else 0,
                 seconds=round(time.perf_counter() - started, 2), socket=str(path))
    finished = threading.Event()

    def stop_serving(signum: int, _frame: Any) -> None:
        log_activity(Activity.MEANING_SERVICE_STOPPED, pid=os.getpid(),
                     signal=signal.Signals(signum).name)
        finished.set()

    signal.signal(signal.SIGTERM, stop_serving)
    signal.signal(signal.SIGINT, stop_serving)
    finished.wait()
    stop.set()
    server.shutdown()
    server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
