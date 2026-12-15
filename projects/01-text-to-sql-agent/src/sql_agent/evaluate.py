"""Execution-accuracy evaluation: run the agent and compare result sets against gold SQL."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from typing import Any

from sql_agent.agent import SQLAgent
from sql_agent.db import Database


def _normalize(rows: list[list[Any]]) -> list[tuple]:
    def cell(value: Any) -> Any:
        if isinstance(value, float):
            return round(value, 2)
        return value

    return sorted((tuple(cell(v) for v in row) for row in rows), key=repr)


def _row_bag(rows: list[list[Any]]) -> list[tuple]:
    return sorted((tuple(sorted(row, key=repr)) for row in _normalize(rows)), key=repr)


def results_match(predicted: list[list[Any]], gold: list[list[Any]]) -> bool:
    """Order-insensitive result comparison (rows and columns).

    Extra columns in the prediction are allowed (e.g. a name next to an id) as long as some
    subset of predicted columns reproduces the gold result exactly.
    """
    if len(predicted) != len(gold):
        return False
    if not gold:
        return True
    gold_bag = _row_bag(gold)
    width = len(gold[0])
    for columns in combinations(range(len(predicted[0])), width):
        if _row_bag([[row[i] for i in columns] for row in predicted]) == gold_bag:
            return True
    return False


def load_questions(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def run_eval(agent: SQLAgent, db: Database, questions: list[dict]) -> dict:
    records = []
    for item in questions:
        result = agent.ask(item["question"])
        gold = db.run_query(item["gold_sql"]).rows
        correct = result.success and results_match(result.rows, gold)
        records.append({"id": item["id"], "correct": correct, **asdict(result)})
        status = "PASS" if correct else "FAIL"
        print(
            f"[{status}] {item['id']}: {item['question']} (attempts={result.attempts}, {result.latency_ms} ms)"
        )

    n = len(records)
    summary = {
        "questions": n,
        "execution_accuracy": round(sum(r["correct"] for r in records) / n, 3) if n else 0.0,
        "valid_sql_rate": round(sum(r["success"] for r in records) / n, 3) if n else 0.0,
        "first_try_rate": round(sum(r["success"] and r["attempts"] == 1 for r in records) / n, 3)
        if n
        else 0.0,
        "self_corrected": sum(r["success"] and r["attempts"] > 1 for r in records),
        "median_latency_ms": int(statistics.median(r["latency_ms"] for r in records)) if n else 0,
    }
    return {"summary": summary, "records": records}


def write_report(report: dict, out_dir: Path, model_id: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    s = report["summary"]
    lines = [
        "# Text-to-SQL evaluation results",
        "",
        f"Model: `{model_id}`",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Questions | {s['questions']} |",
        f"| Execution accuracy | {s['execution_accuracy']:.1%} |",
        f"| Valid SQL rate | {s['valid_sql_rate']:.1%} |",
        f"| Correct SQL on first try | {s['first_try_rate']:.1%} |",
        f"| Queries fixed by self-correction | {s['self_corrected']} |",
        f"| Median latency | {s['median_latency_ms']} ms |",
        "",
        "| ID | Question | Correct | Attempts |",
        "|---|---|---|---|",
    ]
    for r in report["records"]:
        lines.append(
            f"| {r['id']} | {r['question']} | {'yes' if r['correct'] else 'no'} | {r['attempts']} |"
        )
    path = out_dir / "results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
