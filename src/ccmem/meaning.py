"""Client for the resident meaning-search service (ccmem.meaning_service).

The service holds the embedding model and the vectors of every pasteable unit in memory and
listens on a unix socket. One request is one JSON line, the reply one JSON line:

    {"op": "search", "text": "<typed prompt>", "k": 20}
    -> {"ok": true, "ms": 4.1, "version": "...", "hits": [
          {"doc": "<document id>", "similarity": 0.81, "unit": "card", "card": 0.81,
           "items": {"<item key>": 0.79, ...}}, ...]}
    {"op": "ping"}     -> {"ok": true, "model": ..., "device": ..., "vectors": ..., ...}
    {"op": "refresh", "reason": "..."} -> {"ok": true, "embedded": ..., ...}

An error reply is {"ok": false, "error": "..."}. This module loads only the standard
library, so the hook can call it without loading numpy or the model.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ccmem.paths import STATE_DIR

SOCKET_ENV = "CCM_MEANING_SOCKET"
SOCKET_NAME = "meaning.sock"
HOOK_TIMEOUT_SECONDS = 0.15
"""Most time the blocking hook waits for a meaning search."""
SEARCH_DOCUMENTS = 20
"""Documents a search returns, best first."""
MAX_REPLY_BYTES = 8 * 1024 * 1024


def socket_path(state_dir: Path = STATE_DIR) -> Path:
    """The service socket: CCM_MEANING_SOCKET when set, else meaning.sock in state_dir."""
    override = os.environ.get(SOCKET_ENV)
    return Path(override) if override else state_dir / SOCKET_NAME


def item_key(line: str) -> str:
    """Key of a session-summary item line ("- fact: ..."), shared by the service and the
    hook so item similarities survive an index rebuild that reorders items."""
    return hashlib.sha256(line.encode("utf-8")).hexdigest()[:16]


class MeaningDown(Exception):
    """The service did not answer: not running, too slow, or replied with an error."""


@dataclass(frozen=True)
class MeaningHit:
    """A document and its meaning similarity to the typed prompt: the best of its units.
    item_similarity maps a session-summary item key to that item's similarity;
    card_similarity is that of a memory note's card, None when it has no current card."""

    doc_id: str
    similarity: float
    unit: str
    item_similarity: dict[str, float] = field(default_factory=dict)
    card_similarity: float | None = None


@dataclass(frozen=True)
class MeaningResult:
    hits: list[MeaningHit]
    ms: float
    """Round trip as the caller saw it, in milliseconds."""
    cached: bool = False

    def similarity(self) -> dict[str, float]:
        return {hit.doc_id: hit.similarity for hit in self.hits}

    def to_json(self) -> list[dict[str, Any]]:
        return [hit_json(h) for h in self.hits]

    @classmethod
    def from_json(cls, hits: list[dict[str, Any]], ms: float, cached: bool = False
                  ) -> MeaningResult:
        return cls(hits=[MeaningHit(doc_id=h["doc"], similarity=float(h["similarity"]),
                                    unit=h.get("unit", ""),
                                    item_similarity=dict(h.get("items") or {}),
                                    card_similarity=(float(h["card"]) if h.get("card") is not None
                                                     else None))
                         for h in hits], ms=ms, cached=cached)


def hit_json(hit: MeaningHit) -> dict[str, Any]:
    record: dict[str, Any] = {"doc": hit.doc_id, "similarity": hit.similarity, "unit": hit.unit,
                              "items": hit.item_similarity}
    if hit.card_similarity is not None:
        record["card"] = hit.card_similarity
    return record


def request(payload: dict[str, Any], timeout: float, path: Path | None = None
            ) -> dict[str, Any]:
    """Send one request and return the reply. Raises MeaningDown when the socket is
    missing or refuses, the whole exchange takes longer than timeout seconds, or the reply
    says ok false."""
    target = path or socket_path()
    deadline = time.monotonic() + timeout
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(timeout)
            conn.connect(str(target))
            conn.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            received = bytearray()
            while not received.endswith(b"\n"):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                conn.settimeout(remaining)
                chunk = conn.recv(65536)
                if not chunk:
                    break
                received += chunk
                if len(received) > MAX_REPLY_BYTES:
                    raise MeaningDown("reply too large")
    except FileNotFoundError:
        raise MeaningDown(f"service not running (no socket at {target})") from None
    except ConnectionRefusedError:
        raise MeaningDown("service not running (socket refuses connections)") from None
    except TimeoutError:
        raise MeaningDown(f"no answer within {timeout * 1000:.0f} ms") from None
    except OSError as error:
        raise MeaningDown(f"socket error: {error}") from None
    if not received:
        raise MeaningDown("service closed the connection without answering")
    try:
        reply = json.loads(received)
    except json.JSONDecodeError:
        raise MeaningDown("service sent a reply that is not JSON") from None
    if not reply.get("ok"):
        raise MeaningDown(f"service error: {reply.get('error', 'unknown')}")
    return reply


def search(text: str, timeout: float = HOOK_TIMEOUT_SECONDS, k: int = SEARCH_DOCUMENTS,
           path: Path | None = None) -> MeaningResult:
    """The documents most similar in meaning to text, best first."""
    started = time.perf_counter()
    reply = request({"op": "search", "text": text, "k": k}, timeout, path)
    return MeaningResult.from_json(reply.get("hits", []),
                                   ms=round((time.perf_counter() - started) * 1000, 1))
