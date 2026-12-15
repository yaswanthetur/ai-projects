import pytest
from sql_agent.safety import validate_sql

TABLES = {"orders", "dealers"}


def test_allows_select_and_adds_limit():
    result = validate_sql("SELECT * FROM orders", TABLES, "sqlite", max_rows=50)
    assert result.ok
    assert "LIMIT 50" in result.sql


def test_keeps_existing_limit():
    result = validate_sql("SELECT * FROM orders LIMIT 5", TABLES, "sqlite")
    assert result.ok and "LIMIT 5" in result.sql and "LIMIT 200" not in result.sql


def test_allows_ctes_and_unions():
    sql = "WITH recent AS (SELECT * FROM orders) SELECT dealer_id FROM recent UNION SELECT dealer_id FROM dealers"
    assert validate_sql(sql, TABLES, "sqlite").ok


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "DELETE FROM orders",
        "UPDATE orders SET status = 'Open'",
        "INSERT INTO orders VALUES (1)",
        "SELECT 1; DROP TABLE orders",
        "PRAGMA query_only = OFF",
    ],
)
def test_blocks_writes_and_multiple_statements(sql):
    assert not validate_sql(sql, TABLES, "sqlite").ok


def test_blocks_unknown_tables():
    result = validate_sql("SELECT * FROM users", TABLES, "sqlite")
    assert not result.ok and "users" in result.error


def test_reports_syntax_errors():
    result = validate_sql("SELEC * FRM orders", TABLES, "sqlite")
    assert not result.ok
