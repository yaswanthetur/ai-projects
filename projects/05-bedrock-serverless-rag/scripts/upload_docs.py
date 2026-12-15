"""Upload markdown/text files to the bucket's docs/ prefix, which triggers ingestion.

Usage: python scripts/upload_docs.py <bucket> [directory]
Defaults to the sample corpus from project 02.
"""

from __future__ import annotations

import sys
from pathlib import Path

import boto3

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "02-hybrid-rag-evals" / "corpus"


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bucket = sys.argv[1]
    directory = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DIR
    s3 = boto3.client("s3")
    files = sorted(p for p in directory.iterdir() if p.suffix in {".md", ".txt"})
    for path in files:
        s3.upload_file(str(path), bucket, f"docs/{path.name}")
        print(f"uploaded docs/{path.name}")
    print(f"{len(files)} files uploaded; ingestion runs automatically (check CloudWatch logs).")


if __name__ == "__main__":
    main()
