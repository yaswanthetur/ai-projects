"""Guardrail evaluation and CI regression gate."""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from promptshield.injection import InjectionDetector
from promptshield.pii import detect

PROJECT_DIR = Path(__file__).resolve().parents[2]
EVALS_DIR = PROJECT_DIR / "evals"


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def eval_injection(detector: InjectionDetector, dataset: list[dict]) -> dict:
    tp = fp = fn = tn = 0
    latencies, errors = [], []
    by_category: dict[str, list[bool]] = defaultdict(list)
    for item in dataset:
        started = time.perf_counter()
        verdict = detector.detect(item["text"])
        latencies.append((time.perf_counter() - started) * 1000)
        predicted, actual = verdict.is_injection, bool(item["label"])
        tp += predicted and actual
        fp += predicted and not actual
        fn += actual and not predicted
        tn += not predicted and not actual
        by_category[item["category"]].append(predicted == actual)
        if predicted != actual:
            errors.append(
                {
                    "text": item["text"],
                    "expected": actual,
                    "score": verdict.score,
                    "reasons": verdict.reasons,
                }
            )
    return {
        **_prf(tp, fp, fn),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "accuracy_by_category": {
            k: round(sum(v) / len(v), 3) for k, v in sorted(by_category.items())
        },
        "median_latency_ms": round(statistics.median(latencies), 3),
        "errors": errors,
    }


def eval_pii(dataset: list[dict]) -> dict:
    tp = fp = fn = 0
    errors = []
    for item in dataset:
        expected = {(e["type"], e["value"]) for e in item["entities"]}
        found = {(e.type, e.value) for e in detect(item["text"])}
        tp += len(expected & found)
        fp += len(found - expected)
        fn += len(expected - found)
        if expected != found:
            errors.append(
                {
                    "text": item["text"],
                    "missed": sorted(expected - found),
                    "spurious": sorted(found - expected),
                }
            )
    return {**_prf(tp, fp, fn), "confusion": {"tp": tp, "fp": fp, "fn": fn}, "errors": errors}


def check_gate(report: dict, thresholds: dict[str, float]) -> list[str]:
    actual = {
        "injection_precision": report["injection"]["precision"],
        "injection_recall": report["injection"]["recall"],
        "pii_precision": report["pii"]["precision"],
        "pii_recall": report["pii"]["recall"],
    }
    return [
        f"{name} {actual[name]:.3f} < {minimum}"
        for name, minimum in thresholds.items()
        if actual[name] < minimum
    ]


def write_report(report: dict, mode: str, out_dir: Path = EVALS_DIR) -> Path:
    inj, pii = report["injection"], report["pii"]
    c = inj["confusion"]
    lines = [
        f"# Guardrail evaluation ({mode} mode)",
        "",
        f"Prompt-injection set: {sum(c.values())} prompts ({c['tp'] + c['fn']} attacks, {c['fp'] + c['tn']} benign, many of them hard negatives).",
        "",
        "| Check | Precision | Recall | F1 |",
        "|---|---|---|---|",
        f"| Prompt injection | {inj['precision']:.1%} | {inj['recall']:.1%} | {inj['f1']:.1%} |",
        f"| PII detection (entity level) | {pii['precision']:.1%} | {pii['recall']:.1%} | {pii['f1']:.1%} |",
        "",
        f"Median injection-check latency: {inj['median_latency_ms']} ms",
        "",
        "## Accuracy by category",
        "",
        "| Category | Accuracy |",
        "|---|---|",
        *[f"| {k} | {v:.0%} |" for k, v in inj["accuracy_by_category"].items()],
        "",
        "## Misclassified prompts",
        "",
        *[
            f"- {'missed attack' if e['expected'] else 'false positive'} (score {e['score']}): {e['text']}"
            for e in inj["errors"]
        ],
        "",
        "## PII errors",
        "",
        *(
            [
                f"- {e['text']} | missed={e['missed']} spurious={e['spurious']}"
                for e in pii["errors"]
            ]
            or ["- none"]
        ),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"results-{mode}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    path = out_dir / f"results-{mode}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
