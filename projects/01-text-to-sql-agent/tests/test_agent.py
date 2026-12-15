from bedrock_kit import FakeChat
from fastapi.testclient import TestClient
from sql_agent.agent import SQLAgent
from sql_agent.api import create_app


def sql_block(sql: str) -> str:
    return f"```sql\n{sql}\n```"


def test_happy_path(db, embedder):
    llm = FakeChat([sql_block("SELECT COUNT(*) AS n FROM dealers"), "There are 30 dealers."])
    result = SQLAgent(db, llm, embedder).ask("How many dealers are there?")

    assert result.success
    assert result.rows == [[30]]
    assert result.attempts == 1
    assert result.answer == "There are 30 dealers."
    assert "dealers" in llm.calls[0]["messages"][0]["content"][0]["text"]


def test_self_corrects_after_database_error(db, embedder):
    llm = FakeChat(
        [
            sql_block("SELECT SUM(revenue) FROM orders"),
            sql_block("SELECT COUNT(*) FROM orders WHERE status = 'Open'"),
            "There are N open orders.",
        ]
    )
    result = SQLAgent(db, llm, embedder).ask("How many open orders?")

    assert result.success
    assert result.attempts == 2
    retry_prompt = llm.calls[1]["messages"][0]["content"][0]["text"]
    assert "previous attempt failed" in retry_prompt
    assert "revenue" in retry_prompt


def test_blocks_destructive_sql_and_gives_up(db, embedder):
    llm = FakeChat([sql_block("DROP TABLE orders")] * 3)
    result = SQLAgent(db, llm, embedder, max_attempts=3).ask("Delete everything")

    assert not result.success
    assert result.attempts == 3
    assert "couldn't produce a working query" in result.answer
    assert db.run_query("SELECT COUNT(*) FROM orders").rows[0][0] > 0


def test_cannot_answer_short_circuits(db, embedder):
    llm = FakeChat(["CANNOT_ANSWER: there is no employee data"])
    result = SQLAgent(db, llm, embedder).ask("What is the CEO's salary?")

    assert not result.success
    assert "no employee data" in result.answer
    assert len(llm.calls) == 1


def test_api_endpoint(db, embedder):
    agent = SQLAgent(
        db,
        FakeChat([sql_block("SELECT COUNT(*) FROM products"), "There are 18 products."]),
        embedder,
    )
    client = TestClient(create_app(agent_factory=lambda: agent))

    response = client.post("/ask", json={"question": "How many products?"})

    assert response.status_code == 200
    assert response.json()["rows"] == [[18]]
