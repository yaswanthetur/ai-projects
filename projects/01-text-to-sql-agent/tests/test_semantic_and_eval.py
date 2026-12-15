from bedrock_kit import FakeChat
from sql_agent.config import EVAL_QUESTIONS_PATH
from sql_agent.evaluate import load_questions, results_match, run_eval
from sql_agent.semantic import SchemaRetriever, SemanticModel


def test_semantic_model_matches_database(db):
    model = SemanticModel.load()
    assert {t.name for t in model.tables} == set(db.table_names())
    for table in model.tables:
        actual = {c for c in db.describe_tables([table.name]).split() if c.isidentifier()}
        assert set(table.columns) <= actual, table.name


def test_join_path_adds_bridge_tables():
    model = SemanticModel.load()
    assert model.join_path(["dealers", "products"]) == {
        "dealers",
        "orders",
        "order_items",
        "products",
    }


def test_retriever_finds_relevant_tables(embedder):
    retriever = SchemaRetriever(SemanticModel.load(), embedder, top_k=1)
    assert "dealers" in retriever.retrieve_tables("which country has the most dealers")


def test_every_gold_query_runs(db):
    for item in load_questions(EVAL_QUESTIONS_PATH):
        assert db.run_query(item["gold_sql"]).rows, item["id"]


def test_inactive_dealers_exist_for_q12(db):
    q12 = next(q for q in load_questions(EVAL_QUESTIONS_PATH) if q["id"] == "q12")
    assert len(db.run_query(q12["gold_sql"]).rows) >= 3


def test_results_match_is_order_and_extra_column_tolerant():
    assert results_match([[1, "a"], [2, "b"]], [[2, "b"], [1, "a"]])
    assert results_match([["Europe", 10.004]], [[10.0]])
    assert results_match([[3, "x"]], [["x", 3]])
    assert not results_match([[1]], [[2]])
    assert not results_match([[1], [2]], [[1]])


def test_run_eval_scores_gold_sql_as_perfect(db, embedder):
    from sql_agent.agent import SQLAgent

    questions = load_questions(EVAL_QUESTIONS_PATH)[:4]
    responses = []
    for q in questions:
        responses += [f"```sql\n{q['gold_sql']}\n```", "answer"]
    report = run_eval(SQLAgent(db, FakeChat(responses), embedder), db, questions)
    assert report["summary"]["execution_accuracy"] == 1.0
