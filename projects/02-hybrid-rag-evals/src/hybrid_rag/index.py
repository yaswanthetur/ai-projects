"""Persisted hybrid index: chunk store + dense vectors + BM25."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from bedrock_kit import Embedder, cosine_similarity

from hybrid_rag.bm25 import BM25
from hybrid_rag.documents import Chunk


class HybridIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder_name: str = "") -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.embedder_name = embedder_name
        self.bm25 = BM25([c.embedding_text for c in chunks])

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> HybridIndex:
        vectors = embedder.embed([c.embedding_text for c in chunks])
        return cls(chunks, vectors, type(embedder).__name__)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        payload = {"embedder": self.embedder_name, "chunks": [c.to_dict() for c in self.chunks]}
        (directory / "chunks.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> HybridIndex:
        payload = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in payload["chunks"]]
        return cls(chunks, np.load(directory / "vectors.npy"), payload.get("embedder", ""))

    def search_vector(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores = cosine_similarity(query_vector, self.vectors)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]

    def search_bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.scores(query)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(i, scores[i]) for i in order if scores[i] > 0]
