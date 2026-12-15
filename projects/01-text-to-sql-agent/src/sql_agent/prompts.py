from __future__ import annotations

from sql_agent.semantic import SemanticModel

SQL_SYSTEM = """You are an expert analytics engineer who writes {dialect} SQL for business users.

Rules:
- Return exactly one read-only SELECT query in a ```sql fenced block. No other statements.
- Use only the tables and columns shown in the schema. Never invent columns.
- Follow the business rules and metric definitions exactly; they override your own assumptions.
- Use table aliases and qualify ambiguous columns.
- If the question cannot be answered from this schema, reply with CANNOT_ANSWER: <reason> instead of SQL."""

ANSWER_SYSTEM = """You are a concise data analyst. Answer the user's question using only the query result.
Lead with the direct answer, include the key numbers, and keep it to 1-3 sentences.
If the result is empty, say so plainly. Do not mention SQL unless asked."""


def build_context(model: SemanticModel, tables: list[str], ddl: str, examples: list[dict]) -> str:
    selected = set(tables)
    column_notes = "\n".join(
        f"- {t}.{col}: {desc}" for t in tables for col, desc in model.table(t).columns.items()
    )
    joins = "\n".join(
        f"- {r.join}" for r in model.relationships if r.left in selected and r.right in selected
    )
    metrics = "\n".join(
        f"- {m['name']} = {m['expression']}  ({m['description']})" for m in model.metrics
    )
    rules = "\n".join(f"- {rule}" for rule in model.business_rules)
    shots = "\n\n".join(f"Q: {ex['question']}\n```sql\n{ex['sql'].strip()}\n```" for ex in examples)
    return (
        f"## Domain\n{model.description}\n\n"
        f"## Schema\n{ddl}\n\n"
        f"## Column meanings\n{column_notes}\n\n"
        f"## Join paths\n{joins or '- (single table)'}\n\n"
        f"## Metrics\n{metrics}\n\n"
        f"## Business rules\n{rules}\n\n"
        f"## Verified examples\n{shots or '(none)'}"
    )


def sql_prompt(question: str, context: str, previous_sql: str | None, error: str | None) -> str:
    prompt = f"{context}\n\n## Question\n{question}"
    if previous_sql and error:
        prompt += (
            f"\n\n## Your previous attempt failed\n```sql\n{previous_sql}\n```\n"
            f"Error: {error}\n\nFix the query. Return the corrected SQL only."
        )
    return prompt


def answer_prompt(
    question: str, sql: str, columns: list[str], rows: list[list], max_rows: int = 25
) -> str:
    preview = "\n".join(str(tuple(r)) for r in rows[:max_rows])
    more = f"\n... ({len(rows) - max_rows} more rows)" if len(rows) > max_rows else ""
    return f"Question: {question}\n\nSQL:\n{sql}\n\nColumns: {columns}\nRows:\n{preview}{more}"
