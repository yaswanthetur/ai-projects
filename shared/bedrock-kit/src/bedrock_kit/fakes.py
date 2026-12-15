"""Deterministic stand-ins for Bedrock models, used in unit tests and offline CI."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from bedrock_kit.chat import ChatResponse

Responder = Callable[
    [list[dict[str, Any]], str | None, list[dict[str, Any]] | None], "ChatResponse | str"
]


class FakeChat:
    """Replays scripted responses in order, or delegates to a responder function.

    Every call is recorded in :attr:`calls` so tests can assert on prompts and tool configs.
    """

    def __init__(
        self,
        responses: list[ChatResponse | str] | None = None,
        responder: Responder | None = None,
        default: str | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.responder = responder
        self.default = default
        self.calls: list[dict[str, Any]] = []

    def converse(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ChatResponse:
        self.calls.append({"messages": list(messages), "system": system, "tools": tools})
        if self.responder is not None:
            result = self.responder(messages, system, tools)
        elif self.responses:
            result = self.responses.pop(0)
        elif self.default is not None:
            result = self.default
        else:
            raise AssertionError("FakeChat ran out of scripted responses")
        response = ChatResponse(text=result) if isinstance(result, str) else result
        if response.tool_calls and response.stop_reason == "end_turn":
            response.stop_reason = "tool_use"
        return response
