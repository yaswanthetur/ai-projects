"""Text embedders: Amazon Titan on Bedrock, plus a deterministic offline hashing embedder."""

from __future__ import annotations

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import numpy as np

DEFAULT_EMBED_MODEL = "amazon.titan-embed-text-v2:0"
_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dimensions: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class BedrockEmbedder:
    """Titan Text Embeddings v2. Returns L2-normalized vectors of shape ``(n, dimensions)``."""

    def __init__(
        self,
        model_id: str | None = None,
        dimensions: int = 512,
        region: str | None = None,
        client: Any | None = None,
        max_workers: int = 8,
    ) -> None:
        self.model_id = model_id or os.getenv("BEDROCK_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.dimensions = dimensions
        self.max_workers = max_workers
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "bedrock-runtime",
                region_name=region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION"),
                config=Config(retries={"max_attempts": 6, "mode": "adaptive"}),
            )
        self.client = client

    def _embed_one(self, text: str) -> list[float]:
        body = json.dumps(
            {"inputText": text[:50_000], "dimensions": self.dimensions, "normalize": True}
        )
        response = self.client.invoke_model(modelId=self.model_id, body=body)
        return json.loads(response["body"].read())["embedding"]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            vectors = list(pool.map(self._embed_one, texts))
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    """Offline embedder using the hashing trick over unigrams and bigrams.

    It captures lexical overlap only, which is enough for tests, CI, and running demos without
    AWS credentials. Use :class:`BedrockEmbedder` for semantic quality.
    """

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _features(self, text: str) -> list[str]:
        tokens = _TOKEN.findall(text.lower())
        stems = [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in tokens]
        return stems + [f"{a}_{b}" for a, b in zip(stems, stems[1:], strict=False)]

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature in self._features(text):
                digest = hashlib.md5(feature.encode()).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimensions
                sign = 1.0 if digest[4] & 1 else -1.0
                matrix[row, index] += sign
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1.0, norms)


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one vector and each row of ``matrix``."""
    if matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    q = query / (np.linalg.norm(query) or 1.0)
    m = matrix / np.where((n := np.linalg.norm(matrix, axis=1, keepdims=True)) == 0, 1.0, n)
    return m @ q


def get_embedder(provider: str | None = None) -> Embedder:
    provider = (provider or os.getenv("EMBEDDINGS_PROVIDER", "bedrock")).lower()
    if provider == "bedrock":
        return BedrockEmbedder()
    if provider == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Unknown EMBEDDINGS_PROVIDER: {provider!r}")
