from __future__ import annotations

import argparse
import os

from sql_agent.config import DEFAULT_DB_PATH, EVAL_QUESTIONS_PATH, PROJECT_DIR, database_url


def _agent():
    from bedrock_kit import get_chat_model, get_embedder

    from sql_agent.agent import SQLAgent
    from sql_agent.db import Database

    db = Database(database_url())
    return SQLAgent(db, get_chat_model(), get_embedder()), db


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="sql-agent", description="Agentic text-to-SQL analyst on Amazon Bedrock"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("seed", help="Create the sample dealer-sales SQLite database")
    ask = sub.add_parser("ask", help="Ask a question in plain English")
    ask.add_argument("question")
    ask.add_argument("--show-trace", action="store_true")
    sub.add_parser("eval", help="Run the execution-accuracy evaluation")
    serve = sub.add_parser("serve", help="Start the FastAPI server")
    serve.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    if args.command == "seed":
        from sql_agent.seed import build_database

        print(f"Created {build_database(DEFAULT_DB_PATH)}")
    elif args.command == "ask":
        agent, _ = _agent()
        result = agent.ask(args.question)
        print(f"\n{result.answer}\n")
        print(f"SQL ({result.attempts} attempt(s), {result.latency_ms} ms):\n{result.sql}\n")
        if args.show_trace:
            for step in result.trace:
                print(step)
    elif args.command == "eval":
        from sql_agent.evaluate import load_questions, run_eval, write_report

        agent, db = _agent()
        report = run_eval(agent, db, load_questions(EVAL_QUESTIONS_PATH))
        model_id = getattr(agent.llm, "model_id", os.getenv("LLM_PROVIDER", "unknown"))
        path = write_report(report, PROJECT_DIR / "evals", model_id)
        print(f"\n{report['summary']}\nReport written to {path}")
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("sql_agent.api:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
