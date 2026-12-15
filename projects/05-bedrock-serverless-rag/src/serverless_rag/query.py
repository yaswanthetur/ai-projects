"""API Gateway (HTTP API, payload v2) handler: POST /ask {"question": "...", "session_id": "..."}."""

from __future__ import annotations

import hmac
import json
import logging
import os
import time
import uuid
from typing import Any

from serverless_rag import aws
from serverless_rag.core import SYSTEM_PROMPT, build_user_prompt, cited_sources, top_k

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Warm-container cache: index key -> (etag, chunks). Reloads only files whose ETag changed.
_INDEX_CACHE: dict[str, tuple[str, list[dict]]] = {}


def _response(status: int, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def load_chunks(bucket: str, prefix: str) -> list[dict]:
    s3 = aws.client("s3")
    seen = set()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key, etag = obj["Key"], obj["ETag"].strip('"')
            seen.add(key)
            if _INDEX_CACHE.get(key, ("",))[0] != etag:
                payload = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
                _INDEX_CACHE[key] = (etag, payload["chunks"])
    for stale in set(_INDEX_CACHE) - seen:
        del _INDEX_CACHE[stale]
    return [chunk for _, chunks in _INDEX_CACHE.values() for chunk in chunks]


def load_history(table: str, session_id: str, turns: int) -> list[dict[str, Any]]:
    response = aws.client("dynamodb").query(
        TableName=table,
        KeyConditionExpression="session_id = :s",
        ExpressionAttributeValues={":s": {"S": session_id}},
        ScanIndexForward=False,
        Limit=turns,
    )
    messages: list[dict[str, Any]] = []
    for item in reversed(response.get("Items", [])):
        messages.append({"role": "user", "content": [{"text": item["question"]["S"]}]})
        messages.append({"role": "assistant", "content": [{"text": item["answer"]["S"]}]})
    return messages


def save_turn(table: str, session_id: str, question: str, answer: str, ttl_days: int = 7) -> None:
    now = time.time()
    aws.client("dynamodb").put_item(
        TableName=table,
        Item={
            "session_id": {"S": session_id},
            "ts": {"N": str(int(now * 1000))},
            "question": {"S": question},
            "answer": {"S": answer},
            "expires_at": {"N": str(int(now + ttl_days * 86400))},
        },
    )


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    if not hmac.compare_digest(headers.get("x-api-key", ""), os.environ["API_KEY"]):
        return _response(401, {"error": "unauthorized"})

    try:
        body = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError:
        return _response(400, {"error": "body must be JSON"})
    question = str(body.get("question", "")).strip()
    if not 3 <= len(question) <= 2000:
        return _response(400, {"error": "question must be 3-2000 characters"})
    session_id = str(body.get("session_id") or uuid.uuid4())

    started = time.perf_counter()
    try:
        chunks = load_chunks(os.environ["BUCKET"], os.environ.get("INDEX_PREFIX", "index/"))
        if not chunks:
            return _response(
                200,
                {
                    "answer": "No documents have been ingested yet.",
                    "sources": [],
                    "session_id": session_id,
                },
            )
        contexts = top_k(aws.embed(question), chunks, int(os.environ.get("TOP_K", "4")))
        history = load_history(
            os.environ["TABLE"], session_id, int(os.environ.get("HISTORY_TURNS", "3"))
        )
        messages = history + [
            {"role": "user", "content": [{"text": build_user_prompt(question, contexts)}]}
        ]
        answer, usage = aws.converse(SYSTEM_PROMPT, messages)
        save_turn(os.environ["TABLE"], session_id, question, answer)
    except Exception:
        logger.exception("query failed")
        return _response(500, {"error": "internal error"})

    latency_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        json.dumps(
            {
                "session_id": session_id,
                "latency_ms": latency_ms,
                "usage": usage,
                "chunks": len(chunks),
            }
        )
    )
    return _response(
        200,
        {
            "answer": answer,
            "sources": cited_sources(answer, contexts),
            "session_id": session_id,
            "latency_ms": latency_ms,
        },
    )
