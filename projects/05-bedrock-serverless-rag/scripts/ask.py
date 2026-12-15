"""Ask the deployed API a question.

Usage: python scripts/ask.py "How long is the warranty?" [--session <id>]
Reads RAG_API_URL and RAG_API_KEY from the environment, or from `terraform output` in ../infra.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import urllib.request
from pathlib import Path

INFRA = Path(__file__).resolve().parents[1] / "infra"


def terraform_output(name: str) -> str:
    return subprocess.run(
        ["terraform", "output", "-raw", name], cwd=INFRA, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--session", default=None)
    args = parser.parse_args()

    url = os.getenv("RAG_API_URL") or terraform_output("api_url")
    key = os.getenv("RAG_API_KEY") or terraform_output("api_key")
    request = urllib.request.Request(
        url.rstrip("/") + "/ask",
        data=json.dumps({"question": args.question, "session_id": args.session}).encode(),
        headers={"Content-Type": "application/json", "x-api-key": key},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.loads(response.read())
    print(f"\n{body['answer']}\n")
    for source in body.get("sources", []):
        print(f"  [{source['number']}] {source['source']}")
    print(f"\nsession_id={body['session_id']}  latency={body.get('latency_ms')} ms")


if __name__ == "__main__":
    main()
