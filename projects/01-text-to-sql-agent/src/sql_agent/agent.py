"""LangGraph workflow: retrieve schema -> generate SQL -> validate -> execute -> answer.

Validation and execution errors are fed back to the model, which rewrites the query until it
succeeds or ``max_attempts`` is exhausted.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from bedrock_kit import ChatModel, Embedder, extract_code_block, user_message
from langgraph.graph import END, START, StateGraph
from sqlalchemy.exc import SQLAlchemyError

from sql_agent.db import Database
from sql_agent.prompts import ANSWER_SYSTEM, SQL_SYSTEM, answer_prompt, build_context, sql_prompt
from sql_agent.safety import validate_sql
from sql_agent.semantic import SchemaRetriever, SemanticModel


class AgentState(TypedDict, total=False):
    question: str
    tables: list[str]
    context: str
    sql: str
    error: str | None
    cannot_answer: str | None
    attempts: int
    columns: list[str]
    rows: list[list[Any]]
    answer: str
    trace: list[dict[str, Any]]


@dataclass
class AgentResult:
    question: str
    answer: str
    sql: str | None
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    attempts: int = 0
    success: bool = False
    latency_ms: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)


class SQLAgent:
    def __init__(
        self,
        db: Database,
        llm: ChatModel,
        embedder: Embedder,
        semantic_model: SemanticModel | None = None,
        max_attempts: int = 3,
        max_rows: int = 200,
    ) -> None:
        self.db = db
        self.llm = llm
        self.model = semantic_model or SemanticModel.load()
        self.retriever = SchemaRetriever(self.model, embedder)
        self.known_tables = set(db.table_names())
        self.max_attempts = max_attempts
        self.max_rows = max_rows
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("retrieve_schema", self._retrieve_schema)
        graph.add_node("generate_sql", self._generate_sql)
        graph.add_node("validate_sql", self._validate_sql)
        graph.add_node("execute_sql", self._execute_sql)
        graph.add_node("answer", self._answer)

        graph.add_edge(START, "retrieve_schema")
        graph.add_edge("retrieve_schema", "generate_sql")
        graph.add_conditional_edges(
            "generate_sql",
            lambda s: "answer" if s.get("cannot_answer") else "validate_sql",
            ["answer", "validate_sql"],
        )
        graph.add_conditional_edges(
            "validate_sql", self._route_after_check, ["execute_sql", "generate_sql", "answer"]
        )
        graph.add_conditional_edges(
            "execute_sql", self._route_after_check, ["answer", "generate_sql"]
        )
        graph.add_edge("answer", END)
        return graph.compile()

    def _route_after_check(self, state: AgentState) -> str:
        if state.get("error"):
            return "generate_sql" if state.get("attempts", 0) < self.max_attempts else "answer"
        return "execute_sql" if "rows" not in state else "answer"

    def _retrieve_schema(self, state: AgentState) -> AgentState:
        question = state["question"]
        tables = self.retriever.retrieve_tables(question)
        examples = self.retriever.retrieve_examples(question)
        context = build_context(self.model, tables, self.db.describe_tables(tables), examples)
        return {
            "tables": tables,
            "context": context,
            "attempts": 0,
            "trace": [{"step": "retrieve_schema", "tables": tables}],
        }

    def _generate_sql(self, state: AgentState) -> AgentState:
        prompt = sql_prompt(
            state["question"], state["context"], state.get("sql"), state.get("error")
        )
        response = self.llm.converse(
            [user_message(prompt)],
            system=SQL_SYSTEM.format(dialect=self.db.dialect),
            max_tokens=800,
        )
        attempts = state.get("attempts", 0) + 1
        trace = state.get("trace", [])
        if "CANNOT_ANSWER" in response.text and "```" not in response.text:
            reason = response.text.split("CANNOT_ANSWER", 1)[1].lstrip(": ").strip()
            return {
                "cannot_answer": reason,
                "attempts": attempts,
                "trace": trace + [{"step": "cannot_answer", "reason": reason}],
            }
        sql = extract_code_block(response.text, "sql") or response.text.strip()
        return {
            "sql": sql,
            "error": None,
            "attempts": attempts,
            "trace": trace + [{"step": "generate_sql", "attempt": attempts, "sql": sql}],
        }

    def _validate_sql(self, state: AgentState) -> AgentState:
        result = validate_sql(state["sql"], self.known_tables, self.db.dialect, self.max_rows)
        trace = state.get("trace", []) + [
            {"step": "validate_sql", "ok": result.ok, "error": result.error}
        ]
        if not result.ok:
            return {"error": result.error, "trace": trace}
        return {"sql": result.sql, "error": None, "trace": trace}

    def _execute_sql(self, state: AgentState) -> AgentState:
        try:
            result = self.db.run_query(state["sql"])
        except SQLAlchemyError as err:
            message = str(getattr(err, "orig", err)).splitlines()[0]
            return {
                "error": f"Database error: {message}",
                "trace": state.get("trace", []) + [{"step": "execute_sql", "error": message}],
            }
        return {
            "columns": result.columns,
            "rows": result.rows,
            "error": None,
            "trace": state.get("trace", [])
            + [{"step": "execute_sql", "row_count": len(result.rows)}],
        }

    def _answer(self, state: AgentState) -> AgentState:
        if reason := state.get("cannot_answer"):
            return {"answer": f"I can't answer that from the available data: {reason}"}
        if "rows" not in state:
            return {
                "answer": f"I couldn't produce a working query after {state.get('attempts', 0)} attempts. Last error: {state.get('error')}"
            }
        response = self.llm.converse(
            [
                user_message(
                    answer_prompt(state["question"], state["sql"], state["columns"], state["rows"])
                )
            ],
            system=ANSWER_SYSTEM,
            max_tokens=400,
        )
        return {"answer": response.text.strip()}

    def ask(self, question: str) -> AgentResult:
        started = time.perf_counter()
        state = self.graph.invoke({"question": question})
        return AgentResult(
            question=question,
            answer=state.get("answer", ""),
            sql=state.get("sql"),
            columns=state.get("columns", []),
            rows=state.get("rows", []),
            tables=state.get("tables", []),
            attempts=state.get("attempts", 0),
            success="rows" in state,
            latency_ms=int((time.perf_counter() - started) * 1000),
            trace=state.get("trace", []),
        )
