"""MCP client wrapper that exposes server tools in Bedrock Converse ``toolSpec`` format."""

from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from bedrock_kit import tool_spec
from mcp import Client, StdioServerParameters


@dataclass
class ToolInfo:
    name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool

    @property
    def spec(self) -> dict[str, Any]:
        return tool_spec(self.name, self.description, self.input_schema)


def stdio_params(db_path: str | None = None) -> StdioServerParameters:
    env = dict(os.environ)
    if db_path:
        env["FLEET_DB_PATH"] = db_path
    return StdioServerParameters(
        command=sys.executable, args=["-m", "fleet_agents.mcp_server"], env=env
    )


class MCPToolbox:
    """Connects to an MCP server (subprocess over stdio, URL, or in-process server for tests)."""

    def __init__(self, target: Any) -> None:
        self.target = target
        self.tools: dict[str, ToolInfo] = {}
        self._stack: AsyncExitStack | None = None
        self._client: Client | None = None

    async def __aenter__(self) -> MCPToolbox:
        self._stack = AsyncExitStack()
        self._client = await self._stack.enter_async_context(Client(self.target))
        listed = await self._client.list_tools()
        for tool in listed.tools:
            annotations = tool.annotations
            self.tools[tool.name] = ToolInfo(
                name=tool.name,
                description=tool.description or tool.name,
                input_schema=tool.input_schema,
                read_only=bool(annotations and annotations.read_only_hint),
            )
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._stack:
            await self._stack.aclose()

    def specs(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        return [t.spec for name, t in self.tools.items() if names is None or name in names]

    def requires_approval(self, name: str) -> bool:
        tool = self.tools.get(name)
        return tool is None or not tool.read_only

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[Any, bool]:
        """Return ``(output, is_error)``. Structured output is preferred over text when available."""
        if name not in self.tools:
            return f"Unknown tool {name!r}", True
        assert self._client is not None, "use 'async with MCPToolbox(...)'"
        try:
            result = await self._client.call_tool(name, arguments)
        except Exception as err:  # noqa: BLE001 - surface tool failures to the model, not the user
            return f"Tool call failed: {err}", True
        if result.structured_content is not None and not result.is_error:
            return result.structured_content, False
        text = "\n".join(getattr(block, "text", "") for block in result.content)
        try:
            return json.loads(text), bool(result.is_error)
        except (json.JSONDecodeError, TypeError):
            return text, bool(result.is_error)
