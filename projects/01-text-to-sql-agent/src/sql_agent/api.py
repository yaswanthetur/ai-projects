from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from sql_agent.agent import SQLAgent


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class AskResponse(BaseModel):
    answer: str
    sql: str | None
    columns: list[str]
    rows: list[list[Any]]
    tables: list[str]
    attempts: int
    success: bool
    latency_ms: int


@lru_cache
def default_agent() -> SQLAgent:
    from bedrock_kit import get_chat_model, get_embedder

    from sql_agent.config import database_url
    from sql_agent.db import Database

    return SQLAgent(Database(database_url()), get_chat_model(), get_embedder())


def create_app(agent_factory=default_agent) -> FastAPI:
    app = FastAPI(title="Text-to-SQL Agent", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest, agent: SQLAgent = Depends(agent_factory)) -> AskResponse:
        result = agent.ask(request.question)
        return AskResponse(**{k: getattr(result, k) for k in AskResponse.model_fields})

    return app


app = create_app()
