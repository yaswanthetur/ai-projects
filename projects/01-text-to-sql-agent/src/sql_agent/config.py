from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parents[1]
DEFAULT_DB_PATH = PROJECT_DIR / "data" / "sales.db"
SEMANTIC_MODEL_PATH = PACKAGE_DIR / "semantic_model.yaml"
EVAL_QUESTIONS_PATH = PROJECT_DIR / "evals" / "questions.jsonl"


def database_url() -> str:
    """Configured database URL; seeds the sample SQLite database on first use."""
    if url := os.getenv("SQL_AGENT_DB_URL"):
        return url
    if not DEFAULT_DB_PATH.exists():
        from sql_agent.seed import build_database

        build_database(DEFAULT_DB_PATH)
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"
