"""S3-triggered ingestion: docs/<name>.md|.txt -> chunk -> embed -> index/<name>.json."""

from __future__ import annotations

import json
import logging
import os
from typing import Any
from urllib.parse import unquote_plus

from serverless_rag import aws
from serverless_rag.core import chunk_text

logger = logging.getLogger()
logger.setLevel(logging.INFO)

DOCS_PREFIX = "docs/"
SUPPORTED = (".md", ".txt")


def index_key_for(doc_key: str) -> str:
    return os.environ.get("INDEX_PREFIX", "index/") + doc_key.removeprefix(DOCS_PREFIX) + ".json"


def ingest_object(bucket: str, key: str) -> dict[str, Any]:
    s3 = aws.client("s3")
    obj = s3.get_object(Bucket=bucket, Key=key)
    text = obj["Body"].read().decode("utf-8", errors="replace")
    chunks = chunk_text(text)
    index = {
        "source": key,
        "etag": obj.get("ETag", "").strip('"'),
        "chunks": [
            {"id": f"{key}#{n}", "source": key, "text": chunk, "embedding": aws.embed(chunk)}
            for n, chunk in enumerate(chunks)
        ],
    }
    s3.put_object(
        Bucket=bucket,
        Key=index_key_for(key),
        Body=json.dumps(index).encode("utf-8"),
        ContentType="application/json",
    )
    return {"key": key, "chunks": len(chunks)}


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    results = []
    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        key = unquote_plus(record["s3"]["object"]["key"])
        if not key.startswith(DOCS_PREFIX) or not key.lower().endswith(SUPPORTED):
            logger.info("Skipping %s", key)
            continue
        if record.get("eventName", "").startswith("ObjectRemoved"):
            aws.client("s3").delete_object(Bucket=bucket, Key=index_key_for(key))
            results.append({"key": key, "deleted": True})
        else:
            results.append(ingest_object(bucket, key))
        logger.info(json.dumps(results[-1]))
    return {"processed": results}
