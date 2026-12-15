"""Static validation for model-generated SQL before it touches the database."""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

FORBIDDEN = tuple(
    getattr(exp, name)
    for name in (
        "Insert",
        "Update",
        "Delete",
        "Merge",
        "Drop",
        "Create",
        "Alter",
        "TruncateTable",
        "Command",
        "Into",
        "Grant",
        "Pragma",
        "Set",
    )
    if hasattr(exp, name)
)


@dataclass
class ValidationResult:
    ok: bool
    sql: str
    error: str | None = None


def validate_sql(
    sql: str, known_tables: set[str], dialect: str, max_rows: int = 200
) -> ValidationResult:
    """Allow exactly one read-only query over known tables, and cap its row count."""
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except (ParseError, TokenError) as err:
        return ValidationResult(False, sql, f"SQL syntax error: {err}")

    if len(statements) != 1:
        return ValidationResult(False, sql, "Exactly one SQL statement is allowed.")
    tree = statements[0]

    if not isinstance(tree, exp.Query):
        return ValidationResult(False, sql, "Only SELECT queries are allowed.")
    if forbidden := next(iter(tree.find_all(*FORBIDDEN)), None):
        return ValidationResult(False, sql, f"Forbidden operation: {forbidden.key.upper()}.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    referenced = {t.name.lower() for t in tree.find_all(exp.Table)} - cte_names
    known = {t.lower() for t in known_tables}
    if unknown := referenced - known:
        return ValidationResult(
            False,
            sql,
            f"Unknown table(s): {', '.join(sorted(unknown))}. Available: {', '.join(sorted(known))}.",
        )

    if isinstance(tree, exp.Select) and not tree.args.get("limit"):
        tree = tree.limit(max_rows)
    return ValidationResult(True, tree.sql(dialect=dialect, pretty=True))
