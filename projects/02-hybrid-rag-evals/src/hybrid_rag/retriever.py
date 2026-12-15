"""Hybrid retrieval with reciprocal rank fusion and optional reranking."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from bedrock_kit import Embedder

from hybrid_rag.documents import Chunk
from hybrid_rag.index import HybridIndex

Mode = Literal["bm25", "vector", "hybrid"]


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class Reranker(Protocol):
    def rerank(self, query: str, texts: list[str], top_k: int) -> list[tuple[int, float]]: ...


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Fuse ranked lists by summing 1 / (k + rank). Robust to the two retrievers' incomparable scores."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class BedrockReranker:
    """Cohere Rerank (or Amazon Rerank) via the Bedrock Agent Runtime ``rerank`` API."""

    def __init__(
        self,
        model_id: str = "cohere.rerank-v3-5:0",
        region: str | None = None,
        client: Any | None = None,
    ):
        self.region = (
            region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
        )
        self.model_arn = f"arn:aws:bedrock:{self.region}::foundation-model/{model_id}"
        if client is None:
            import boto3

            client = boto3.client("bedrock-agent-runtime", region_name=self.region)
        self.client = client

    def rerank(self, query: str, texts: list[str], top_k: int) -> list[tuple[int, float]]:
        response = self.client.rerank(
            queries=[{"type": "TEXT", "textQuery": {"text": query}}],
            sources=[
                {
                    "type": "INLINE",
                    "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": t}},
                }
                for t in texts
            ],
            rerankingConfiguration={
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "numberOfResults": min(top_k, len(texts)),
                    "modelConfiguration": {"modelArn": self.model_arn},
                },
            },
        )
        return [(r["index"], float(r["relevanceScore"])) for r in response["results"]]


class HybridRetriever:
    def __init__(
        self,
        index: HybridIndex,
        embedder: Embedder,
        reranker: Reranker | None = None,
        mode: Mode = "hybrid",
        candidates: int = 20,
        top_k: int = 5,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.mode = mode
        self.candidates = candidates
        self.top_k = top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = top_k or self.top_k
        rankings: list[list[tuple[int, float]]] = []
        if self.mode in ("bm25", "hybrid"):
            rankings.append(self.index.search_bm25(query, self.candidates))
        if self.mode in ("vector", "hybrid"):
            rankings.append(
                self.index.search_vector(self.embedder.embed([query])[0], self.candidates)
            )

        if len(rankings) == 1:
            fused = rankings[0]
        else:
            fused = reciprocal_rank_fusion([[i for i, _ in r] for r in rankings])

        if self.reranker is not None and fused:
            pool = fused[: self.candidates]
            reranked = self.reranker.rerank(
                query, [self.index.chunks[i].embedding_text for i, _ in pool], top_k
            )
            fused = [(pool[j][0], score) for j, score in reranked]

        return [RetrievedChunk(self.index.chunks[i], score) for i, score in fused[:top_k]]
