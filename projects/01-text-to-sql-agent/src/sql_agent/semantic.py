"""Semantic model loading and schema retrieval."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from bedrock_kit import Embedder, cosine_similarity

from sql_agent.config import SEMANTIC_MODEL_PATH


@dataclass
class TableSpec:
    name: str
    description: str
    synonyms: list[str] = field(default_factory=list)
    columns: dict[str, str] = field(default_factory=dict)

    def to_document(self) -> str:
        columns = "; ".join(f"{name}: {desc}" for name, desc in self.columns.items())
        return f"Table {self.name}. {self.description} Also called: {', '.join(self.synonyms)}. Columns: {columns}"


@dataclass
class Relationship:
    left: str
    right: str
    join: str


@dataclass
class SemanticModel:
    name: str
    description: str
    tables: list[TableSpec]
    relationships: list[Relationship]
    metrics: list[dict]
    business_rules: list[str]
    verified_queries: list[dict]

    @classmethod
    def load(cls, path: Path = SEMANTIC_MODEL_PATH) -> SemanticModel:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            name=raw["name"],
            description=raw["description"],
            tables=[TableSpec(**t) for t in raw["tables"]],
            relationships=[Relationship(**r) for r in raw.get("relationships", [])],
            metrics=raw.get("metrics", []),
            business_rules=raw.get("business_rules", []),
            verified_queries=raw.get("verified_queries", []),
        )

    def table(self, name: str) -> TableSpec:
        return next(t for t in self.tables if t.name == name)

    def join_path(self, tables: list[str]) -> set[str]:
        """Return ``tables`` plus every table on the shortest join path connecting them."""
        graph: dict[str, set[str]] = {t.name: set() for t in self.tables}
        for rel in self.relationships:
            graph[rel.left].add(rel.right)
            graph[rel.right].add(rel.left)

        selected = set(tables)
        anchor = tables[0] if tables else None
        for target in tables[1:]:
            parents: dict[str, str | None] = {anchor: None}
            queue = deque([anchor])
            while queue and target not in parents:
                node = queue.popleft()
                for neighbor in graph[node] - parents.keys():
                    parents[neighbor] = node
                    queue.append(neighbor)
            node = target if target in parents else None
            while node is not None:
                selected.add(node)
                node = parents[node]
        return selected


class SchemaRetriever:
    """Selects the tables and few-shot examples most relevant to a question.

    On a four-table demo schema this mostly returns everything; it exists because real
    warehouses have hundreds of tables and the full schema does not fit in a prompt.
    """

    def __init__(
        self, model: SemanticModel, embedder: Embedder, top_k: int = 2, n_examples: int = 2
    ):
        self.model = model
        self.embedder = embedder
        self.top_k = top_k
        self.n_examples = n_examples
        self._table_matrix = embedder.embed([t.to_document() for t in model.tables])
        questions = [q["question"] for q in model.verified_queries]
        self._example_matrix = embedder.embed(questions) if questions else np.zeros((0, 1))

    def retrieve_tables(self, question: str) -> list[str]:
        query = self.embedder.embed([question])[0]
        scores = cosine_similarity(query, self._table_matrix)
        ranked = [self.model.tables[i].name for i in np.argsort(-scores)[: self.top_k]]
        connected = self.model.join_path(ranked)
        return [t.name for t in self.model.tables if t.name in connected]

    def retrieve_examples(self, question: str) -> list[dict]:
        if not len(self._example_matrix):
            return []
        query = self.embedder.embed([question])[0]
        scores = cosine_similarity(query, self._example_matrix)
        return [self.model.verified_queries[i] for i in np.argsort(-scores)[: self.n_examples]]
