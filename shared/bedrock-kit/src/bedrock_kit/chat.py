"""Chat models built on the Bedrock Converse API.

Messages use the Converse wire format everywhere so tool-use turns round-trip without
conversion: ``{"role": "user" | "assistant", "content": [{"text": ...} | {"toolUse": ...} | ...]}``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_CHAT_MODEL = "us.anthropic.claude-3-5-haiku-20241022-v1:0"


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ChatResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: dict[str, int] = field(default_factory=dict)
    message: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.message:
            self.message = assistant_message(self.text, self.tool_calls)


class ChatModel(Protocol):
    def converse(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ChatResponse: ...


def user_message(text: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"text": text}]}


def assistant_message(text: str, tool_calls: list[ToolCall] | None = None) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"text": text}] if text else []
    for call in tool_calls or []:
        content.append({"toolUse": {"toolUseId": call.id, "name": call.name, "input": call.input}})
    return {"role": "assistant", "content": content}


def tool_results_message(results: list[tuple[str, Any, bool]]) -> dict[str, Any]:
    """Build the user turn that answers tool calls. Each result is ``(tool_use_id, output, is_error)``."""
    content = []
    for tool_use_id, output, is_error in results:
        if isinstance(output, dict):
            block = {"json": output}
        else:
            block = {"text": output if isinstance(output, str) else json.dumps(output, default=str)}
        content.append(
            {
                "toolResult": {
                    "toolUseId": tool_use_id,
                    "content": [block],
                    "status": "error" if is_error else "success",
                }
            }
        )
    return {"role": "user", "content": content}


def tool_spec(name: str, description: str, input_schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "toolSpec": {
            "name": name,
            "description": description,
            "inputSchema": {"json": input_schema},
        }
    }


class BedrockChat:
    """Chat model backed by ``bedrock-runtime.converse``."""

    def __init__(
        self,
        model_id: str | None = None,
        region: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model_id = model_id or os.getenv("BEDROCK_CHAT_MODEL", DEFAULT_CHAT_MODEL)
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "bedrock-runtime",
                region_name=region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION"),
                config=Config(retries={"max_attempts": 6, "mode": "adaptive"}, read_timeout=120),
            )
        self.client = client

    def converse(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ChatResponse:
        kwargs: dict[str, Any] = {
            "modelId": self.model_id,
            "messages": messages,
            "inferenceConfig": {"temperature": temperature, "maxTokens": max_tokens},
        }
        if system:
            kwargs["system"] = [{"text": system}]
        if tools:
            kwargs["toolConfig"] = {"tools": tools}

        response = self.client.converse(**kwargs)
        message = response["output"]["message"]
        texts, calls = [], []
        for block in message.get("content", []):
            if "text" in block:
                texts.append(block["text"])
            elif "toolUse" in block:
                use = block["toolUse"]
                calls.append(
                    ToolCall(id=use["toolUseId"], name=use["name"], input=use.get("input", {}))
                )
        return ChatResponse(
            text="".join(texts),
            tool_calls=calls,
            stop_reason=response.get("stopReason", "end_turn"),
            usage=response.get("usage", {}),
            message=message,
        )


def get_chat_model(provider: str | None = None) -> ChatModel:
    provider = (provider or os.getenv("LLM_PROVIDER", "bedrock")).lower()
    if provider == "bedrock":
        return BedrockChat()
    if provider == "fake":
        from bedrock_kit.fakes import FakeChat

        return FakeChat(default="(fake model) Set LLM_PROVIDER=bedrock for real answers.")
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}")
