from __future__ import annotations

import argparse
import json
import sys

from promptshield.evaluate import (
    EVALS_DIR,
    check_gate,
    eval_injection,
    eval_pii,
    load_jsonl,
    write_report,
)
from promptshield.factory import build_detector, build_guardrail


def main() -> None:
    parser = argparse.ArgumentParser(prog="promptshield", description="Guardrails for LLM apps")
    parser.add_argument(
        "--mode",
        choices=["heuristic", "llm", "hybrid"],
        default="heuristic",
        help="Injection detector (llm and hybrid call Amazon Bedrock)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Run input guards on a piece of text")
    check.add_argument("text")
    ev = sub.add_parser("eval", help="Evaluate detectors on the labeled datasets")
    ev.add_argument(
        "--gate",
        action="store_true",
        help="Exit non-zero if metrics fall below evals/thresholds.json",
    )
    serve = sub.add_parser("serve", help="Start the FastAPI server")
    serve.add_argument("--port", type=int, default=8004)
    args = parser.parse_args()

    if args.command == "check":
        decision = build_guardrail(args.mode).check_input(args.text)
        print(
            json.dumps(
                {
                    "allowed": decision.allowed,
                    "text": decision.text,
                    "violations": [v.__dict__ for v in decision.violations],
                },
                indent=2,
            )
        )
    elif args.command == "eval":
        report = {
            "injection": eval_injection(
                build_detector(args.mode), load_jsonl(EVALS_DIR / "injection.jsonl")
            ),
            "pii": eval_pii(load_jsonl(EVALS_DIR / "pii.jsonl")),
        }
        path = write_report(report, args.mode)
        inj, pii = report["injection"], report["pii"]
        print(
            f"injection  precision={inj['precision']:.3f} recall={inj['recall']:.3f} f1={inj['f1']:.3f}"
        )
        print(
            f"pii        precision={pii['precision']:.3f} recall={pii['recall']:.3f} f1={pii['f1']:.3f}"
        )
        print(f"Report: {path}")
        if args.gate:
            thresholds = json.loads((EVALS_DIR / "thresholds.json").read_text())[args.mode]
            if failures := check_gate(report, thresholds):
                print("GATE FAILED:\n  " + "\n  ".join(failures))
                sys.exit(1)
            print("Gate passed.")
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("promptshield.api:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
