from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from hybrid_rag.pipeline import RAGPipeline


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Source(BaseModel):
    number: int
    chunk_id: str
    title: str
    section: str
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    refused: bool
    sources: list[Source]


@lru_cache
def default_pipeline() -> RAGPipeline:
    return RAGPipeline.from_env()


def create_app(pipeline_factory=default_pipeline) -> FastAPI:
    app = FastAPI(title="Hybrid RAG", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/query", response_model=QueryResponse)
    def query(
        request: QueryRequest, pipeline: RAGPipeline = Depends(pipeline_factory)
    ) -> QueryResponse:
        answer = pipeline.query(request.question)
        return QueryResponse(
            answer=answer.text,
            citations=answer.citations,
            refused=answer.refused,
            sources=[
                Source(
                    number=n,
                    chunk_id=rc.chunk.id,
                    title=rc.chunk.title,
                    section=rc.chunk.section,
                    score=rc.score,
                    text=rc.chunk.text,
                )
                for n, rc in enumerate(answer.contexts, start=1)
            ],
        )

    return app


app = create_app()
