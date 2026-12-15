from __future__ import annotations

import os
from pathlib import Path

from bedrock_kit import ChatModel, Embedder, get_chat_model, get_embedder

from hybrid_rag.documents import chunk_document, load_corpus
from hybrid_rag.generate import Answer, AnswerGenerator
from hybrid_rag.index import HybridIndex
from hybrid_rag.retriever import BedrockReranker, HybridRetriever, Mode, Reranker

PROJECT_DIR = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_DIR / "corpus"
INDEX_DIR = PROJECT_DIR / ".index"


def build_index(corpus_dir: Path, embedder: Embedder) -> HybridIndex:
    chunks = [chunk for doc in load_corpus(corpus_dir) for chunk in chunk_document(doc)]
    return HybridIndex.build(chunks, embedder)


class RAGPipeline:
    def __init__(
        self,
        index: HybridIndex,
        embedder: Embedder,
        llm: ChatModel,
        reranker: Reranker | None = None,
        mode: Mode = "hybrid",
        top_k: int = 5,
    ) -> None:
        self.retriever = HybridRetriever(index, embedder, reranker=reranker, mode=mode, top_k=top_k)
        self.generator = AnswerGenerator(llm)

    def query(self, question: str) -> Answer:
        return self.generator.generate(question, self.retriever.retrieve(question))

    @classmethod
    def from_env(cls, index_dir: Path = INDEX_DIR, corpus_dir: Path = CORPUS_DIR) -> RAGPipeline:
        embedder = get_embedder()
        index = HybridIndex.load(index_dir) if (index_dir / "chunks.json").exists() else None
        if index is None or index.embedder_name != type(embedder).__name__:
            index = build_index(corpus_dir, embedder)
            index.save(index_dir)
        reranker = BedrockReranker() if os.getenv("RERANKER", "none").lower() == "bedrock" else None
        return cls(index, embedder, get_chat_model(), reranker=reranker)
