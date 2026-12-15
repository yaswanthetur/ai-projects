import pytest
from bedrock_kit import HashingEmbedder
from sql_agent.db import Database
from sql_agent.seed import build_database


@pytest.fixture(scope="session")
def db(tmp_path_factory) -> Database:
    path = build_database(tmp_path_factory.mktemp("data") / "sales.db")
    return Database(f"sqlite:///{path.as_posix()}")


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()
