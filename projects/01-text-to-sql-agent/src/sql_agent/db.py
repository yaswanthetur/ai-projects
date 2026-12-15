"""Read-only database access with schema introspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import create_engine, event, inspect, text

SQLGLOT_DIALECTS = {
    "sqlite": "sqlite",
    "postgresql": "postgres",
    "mysql": "mysql",
    "snowflake": "snowflake",
}


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]


class Database:
    def __init__(self, url: str) -> None:
        self.engine = create_engine(url)
        if self.engine.dialect.name == "sqlite":
            # Defense in depth: SQL validation should already block writes.
            @event.listens_for(self.engine, "connect")
            def _read_only(dbapi_conn, _record):
                dbapi_conn.execute("PRAGMA query_only = ON")

    @property
    def dialect(self) -> str:
        return SQLGLOT_DIALECTS.get(self.engine.dialect.name, self.engine.dialect.name)

    def table_names(self) -> list[str]:
        return inspect(self.engine).get_table_names()

    def describe_tables(self, tables: list[str], sample_rows: int = 3) -> str:
        """Render compact DDL plus sample rows; sample values help the model match literals."""
        inspector = inspect(self.engine)
        blocks = []
        with self.engine.connect() as conn:
            for table in tables:
                pk = set(inspector.get_pk_constraint(table).get("constrained_columns", []))
                fks = {
                    col: f"{fk['referred_table']}.{fk['referred_columns'][i]}"
                    for fk in inspector.get_foreign_keys(table)
                    for i, col in enumerate(fk["constrained_columns"])
                }
                lines = []
                for col in inspector.get_columns(table):
                    line = f"  {col['name']} {col['type']}"
                    if col["name"] in pk:
                        line += " PRIMARY KEY"
                    if col["name"] in fks:
                        line += f" REFERENCES {fks[col['name']]}"
                    lines.append(line)
                ddl = f"CREATE TABLE {table} (\n" + ",\n".join(lines) + "\n);"
                rows = conn.execute(text(f'SELECT * FROM "{table}" LIMIT {sample_rows}')).fetchall()
                samples = "\n".join(f"  {tuple(r)}" for r in rows)
                blocks.append(f"{ddl}\n-- sample rows:\n{samples}")
        return "\n\n".join(blocks)

    def run_query(self, sql: str) -> QueryResult:
        with self.engine.connect() as conn:
            result = conn.execute(text(sql))
            return QueryResult(
                columns=list(result.keys()), rows=[list(r) for r in result.fetchall()]
            )
