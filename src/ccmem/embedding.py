"""Local sentence-transformers embeddings, one loaded model per process per name.

bge-small-en-v1.5 prefixes queries with its retrieval instruction and embeds passages
bare. bge-m3 dense retrieval takes no instruction on either side.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from ccmem.types import EmbeddingModel


@dataclass(frozen=True)
class ModelSpec:
    dimension: int
    max_seq_length: int
    query_prefix: str
    passage_prefix: str
    batch_tokens: int


MODEL_SPECS: dict[EmbeddingModel, ModelSpec] = {
    EmbeddingModel.BGE_SMALL: ModelSpec(
        dimension=384,
        max_seq_length=512,
        query_prefix="Represent this sentence for searching relevant passages: ",
        passage_prefix="",
        batch_tokens=64 * 512,
    ),
    EmbeddingModel.BGE_M3: ModelSpec(
        dimension=1024,
        max_seq_length=8192,
        query_prefix="",
        passage_prefix="",
        batch_tokens=16 * 1024,
    ),
}

_models: dict[EmbeddingModel, object] = {}
_lock = threading.Lock()


def load_model(model: EmbeddingModel):
    """The process-wide SentenceTransformer for this model, loaded on first use."""
    with _lock:
        loaded = _models.get(model)
        if loaded is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            loaded = SentenceTransformer(model.value, device=device)
            loaded.max_seq_length = MODEL_SPECS[model].max_seq_length
            if device == "cuda":
                loaded.half()
            _models[model] = loaded
        return loaded


def embed_passages(model: EmbeddingModel, texts: list[str]) -> np.ndarray:
    """Unit-normalised float32 passage vectors, batched by length to bound GPU memory."""
    spec = MODEL_SPECS[model]
    encoder = load_model(model)
    tokenizer = encoder.tokenizer
    prefixed = [spec.passage_prefix + t for t in texts]
    lengths = [
        min(len(tokenizer(t, add_special_tokens=True, truncation=False)["input_ids"]), spec.max_seq_length)
        for t in prefixed
    ]
    order = sorted(range(len(texts)), key=lambda i: lengths[i], reverse=True)
    vectors = np.zeros((len(texts), spec.dimension), dtype=np.float32)
    start = 0
    while start < len(order):
        longest = max(lengths[order[start]], 1)
        size = max(1, spec.batch_tokens // longest)
        batch = order[start : start + size]
        encoded = encoder.encode(
            [prefixed[i] for i in batch],
            batch_size=len(batch),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors[batch] = encoded.astype(np.float32)
        start += size
    return vectors


def embed_query(model: EmbeddingModel, text: str) -> np.ndarray:
    spec = MODEL_SPECS[model]
    encoder = load_model(model)
    return encoder.encode(
        spec.query_prefix + text,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


class Timings:
    """Wall-clock samples in milliseconds, keyed by label."""

    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {}

    def record(self, label: str, started: float) -> None:
        self.samples.setdefault(label, []).append((time.perf_counter() - started) * 1000)

    def percentiles(self, label: str) -> tuple[float, float]:
        values = np.array(self.samples.get(label, [0.0]))
        return float(np.percentile(values, 50)), float(np.percentile(values, 95))


query_timings = Timings()
