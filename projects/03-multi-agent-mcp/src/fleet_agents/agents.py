"""Specialist agents: a tool-use loop over a subset of MCP tools."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from bedrock_kit import ChatModel, ToolCall, tool_results_message, user_message

from fleet_agents.toolbox import MCPToolbox

Approver = Callable[[ToolCall], Awaitable[bool]]


async def deny_all(call: ToolCall) -> bool:
    return False


@dataclass
class Specialist:
    name: str
    description: str
    system_prompt: str
    tools: list[str]


@dataclass
class SpecialistResult:
    agent: str
    task: str
    output: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


MAINTENANCE = Specialist(
    name="maintenance",
    description="Machine status, hours, fault codes, service due, and work orders (can create work orders).",
    system_prompt=(
        "You are a fleet maintenance planner. Use tools to look up machines and work orders before answering. "
        "Never guess IDs or numbers. Only create a work order when the task explicitly asks for one and no open "
        "work order already covers the issue. Report findings as short factual bullet points with asset IDs."
    ),
    tools=["list_assets", "get_asset", "list_work_orders", "create_work_order"],
)

PARTS = Specialist(
    name="parts",
    description="Parts catalog search, stock levels, lead times, and reserving parts against work orders.",
    system_prompt=(
        "You are a parts specialist. Use tools to find compatible parts and check stock before answering. "
        "Always give part numbers, quantity on hand, and lead time. Only reserve parts when the task explicitly "
        "asks and a work order ID is known. Report findings as short factual bullet points."
    ),
    tools=["search_parts", "check_part_stock", "reserve_part"],
)

SPECIALISTS = {s.name: s for s in (MAINTENANCE, PARTS)}


async def run_specialist(
    specialist: Specialist,
    task: str,
    llm: ChatModel,
    toolbox: MCPToolbox,
    approver: Approver = deny_all,
    max_steps: int = 6,
) -> SpecialistResult:
    messages: list[dict[str, Any]] = [user_message(task)]
    specs = toolbox.specs(specialist.tools)
    calls_made: list[dict[str, Any]] = []

    for _ in range(max_steps):
        response = await asyncio.to_thread(
            llm.converse, messages, system=specialist.system_prompt, tools=specs, max_tokens=1000
        )
        messages.append(response.message)
        if not response.tool_calls:
            return SpecialistResult(specialist.name, task, response.text.strip(), calls_made)

        results = []
        for call in response.tool_calls:
            if call.name not in specialist.tools:
                output, is_error = (
                    f"Tool {call.name!r} is not available to the {specialist.name} agent.",
                    True,
                )
            elif toolbox.requires_approval(call.name) and not await approver(call):
                output, is_error = (
                    "The user declined this action. Do not retry it; report that it was not performed.",
                    True,
                )
            else:
                output, is_error = await toolbox.call(call.name, call.input)
            calls_made.append({"tool": call.name, "input": call.input, "is_error": is_error})
            if isinstance(output, list):
                output = {"results": output}
            results.append((call.id, output, is_error))
        messages.append(tool_results_message(results))

    summary = json.dumps(calls_made, default=str)
    return SpecialistResult(
        specialist.name, task, f"Stopped after {max_steps} steps. Tool calls: {summary}", calls_made
    )
