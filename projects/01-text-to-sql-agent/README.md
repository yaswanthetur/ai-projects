# 01 · Agentic Text-to-SQL Analyst

Business users ask questions in plain English ("Which region generated the most revenue in 2025?") and get a
correct answer backed by a validated SQL query. It is the open-source equivalent of a Snowflake Cortex
Analyst workflow: a **semantic model** supplies business meaning, the agent **retrieves only the relevant
schema**, **validates** the generated SQL, and **repairs its own mistakes** using database errors.

## How it works

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve schema<br/>tables + join path + verified examples]
    R --> G[Generate SQL<br/>Claude on Bedrock]
    G -->|CANNOT_ANSWER| A
    G --> V{Validate<br/>SQLGlot}
    V -->|unsafe / unknown table| G
    V -->|ok| E{Execute<br/>read-only}
    E -->|DB error| G
    E -->|rows| A[Answer in plain English]
```

| Component | File | Notes |
|---|---|---|
| Semantic model | `src/sql_agent/semantic_model.yaml` | Table/column descriptions, synonyms, metric definitions (e.g. revenue excludes cancelled orders), business rules, verified queries |
| Schema retrieval | `semantic.py` | Embeds table docs, picks top-k tables, adds bridge tables on the shortest join path, retrieves similar verified queries as few-shot examples |
| SQL guardrails | `safety.py` | Single statement, `SELECT`/CTE/`UNION` only, no DDL/DML/PRAGMA, known tables only, row limit injected |
| Agent graph | `agent.py` | LangGraph state machine with bounded retries (`max_attempts=3`) and a full step trace |
| Defense in depth | `db.py` | SQLite connections run with `PRAGMA query_only = ON` (use a read-only role on Postgres/Snowflake) |
| Evaluation | `evaluate.py`, `evals/questions.jsonl` | 16 questions (easy → hard) with gold SQL; execution accuracy compares result sets, order-insensitive |

## Run it

```bash
uv sync --all-packages
cd projects/01-text-to-sql-agent
uv run sql-agent seed                     # builds data/sales.db (30 dealers, 18 products, 2,500 orders)

# Needs Bedrock access (see docs/aws-setup.md)
uv run sql-agent ask "Which region generated the most revenue in 2025?" --show-trace
uv run sql-agent eval                     # writes evals/results.md
uv run sql-agent serve                    # POST http://127.0.0.1:8001/ask {"question": "..."}
```

Example (illustrative; exact SQL varies by model):

```text
$ sql-agent ask "What is the order cancellation rate by region?"
SQL (1 attempt(s)):
SELECT d.region,
       ROUND(100.0 * SUM(CASE WHEN o.status = 'Cancelled' THEN 1 ELSE 0 END) / COUNT(*), 2) AS cancellation_rate
FROM orders AS o JOIN dealers AS d ON o.dealer_id = d.dealer_id
GROUP BY d.region
LIMIT 200
```

## Evaluation

`sql-agent eval` reports execution accuracy, valid-SQL rate, first-try success rate, how many queries the
self-correction loop rescued, and median latency, then writes a per-question table to `evals/results.md`.
The gold queries themselves are checked in CI (`test_every_gold_query_runs`), so the benchmark can't silently rot.

## Tests

```bash
uv run pytest projects/01-text-to-sql-agent/tests
```

Covers SQL guardrails (DROP, multi-statement, PRAGMA, unknown tables), the self-correction loop, the give-up
path, out-of-scope questions, the API, the semantic model staying in sync with the database, and the
evaluation scorer itself.

## Design decisions

- **Semantic layer over raw DDL.** Most text-to-SQL errors come from business definitions ("revenue" excludes cancellations), not syntax. Encoding them once in YAML fixes a whole class of errors.
- **Validate before execute.** SQLGlot parses the query so safety checks work on the syntax tree, not on regexes.
- **Errors are feedback.** Validation and database errors are passed back to the model verbatim, which fixes most column-name and join mistakes in one retry.
- **Swap the warehouse with one URL.** `SQL_AGENT_DB_URL` accepts any SQLAlchemy URL; the dialect is passed through to SQLGlot.
