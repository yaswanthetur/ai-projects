"""AWS clients and Bedrock calls. Clients are created once per Lambda container and reused."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any


@lru_cache
def client(service: str) -> Any:
    import boto3
    from botocore.config import Config

    return boto3.client(service, config=Config(retries={"max_attempts": 5, "mode": "adaptive"}))


def embed(text: str) -> list[float]:
    response = client("bedrock-runtime").invoke_model(
        modelId=os.environ["EMBED_MODEL_ID"],
        body=json.dumps({"inputText": text[:40_000], "dimensions": 512, "normalize": True}),
    )
    return json.loads(response["body"].read())["embedding"]


def converse(
    system: str, messages: list[dict[str, Any]], max_tokens: int = 600
) -> tuple[str, dict[str, int]]:
    response = client("bedrock-runtime").converse(
        modelId=os.environ["CHAT_MODEL_ID"],
        system=[{"text": system}],
        messages=messages,
        inferenceConfig={"maxTokens": max_tokens, "temperature": 0.0},
    )
    text = "".join(block.get("text", "") for block in response["output"]["message"]["content"])
    return text, response.get("usage", {})
