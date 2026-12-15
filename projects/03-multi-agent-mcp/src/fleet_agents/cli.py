from __future__ import annotations

import argparse
import asyncio
import json
import uuid

from bedrock_kit import ToolCall, get_chat_model

from fleet_agents.copilot import FleetCopilot
from fleet_agents.fleet_db import DEFAULT_DB_PATH, seed
from fleet_agents.toolbox import MCPToolbox, stdio_params


async def ask_user_approval(call: ToolCall) -> bool:
    print(f"\n  [approval needed] Agent wants to run {call.name} with {json.dumps(call.input)}")
    reply = await asyncio.to_thread(input, "  Approve? [y/N] ")
    return reply.strip().lower() in {"y", "yes"}


async def chat(show_route: bool) -> None:
    async with MCPToolbox(stdio_params()) as toolbox:
        print(f"Connected to MCP server 'fleet-ops' with tools: {', '.join(toolbox.tools)}")
        copilot = FleetCopilot(get_chat_model(), toolbox, approver=ask_user_approval)
        thread_id = str(uuid.uuid4())
        print("Ask about machines, faults, work orders, or parts. Type 'exit' to quit.\n")
        while True:
            question = (await asyncio.to_thread(input, "you> ")).strip()
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue
            result = await copilot.ask(question, thread_id=thread_id)
            if show_route:
                print(
                    f"  route: supervisor -> {' -> '.join(result.route) or '(no specialists)'} -> respond"
                )
            print(f"copilot> {result.answer}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="fleet-agents", description="Multi-agent fleet copilot over MCP"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("seed", help="Reset the sample fleet database")
    chat_cmd = sub.add_parser("chat", help="Interactive chat (spawns the MCP server over stdio)")
    chat_cmd.add_argument(
        "--show-route", action="store_true", help="Print which specialists handled each turn"
    )
    args = parser.parse_args()

    if args.command == "seed":
        print(f"Seeded {seed(DEFAULT_DB_PATH)}")
    elif args.command == "chat":
        asyncio.run(chat(args.show_route))


if __name__ == "__main__":
    main()
