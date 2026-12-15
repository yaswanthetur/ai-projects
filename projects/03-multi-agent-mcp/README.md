# 03 · Multi-Agent Fleet Copilot over MCP

A fleet-operations copilot for heavy equipment. A **supervisor agent** breaks each request into tasks for
**specialist agents** (maintenance, parts). The specialists get their tools from a **Model Context Protocol
(MCP) server**, and any tool that changes data needs **human approval**. Conversation memory persists per
thread, so follow-ups like "reserve the part for that work order" work.

## How it works

```mermaid
flowchart TB
    U[User] --> S{Supervisor<br/>LangGraph}
    S -->|task| M[Maintenance agent]
    S -->|task| P[Parts agent]
    M & P -->|findings| S
    S -->|finish| R[Respond]
    M & P <-->|MCP tools| X[(fleet-ops MCP server<br/>stdio)]
    X --> DB[(SQLite: assets,<br/>parts, work orders)]
    M & P -.write tool.-> H[Human approval]
```

| Component | File | Notes |
|---|---|---|
| MCP server | `mcp_server.py` | 7 tools (assets, work orders, parts, stock, reservations). Read-only tools are annotated `read_only_hint=True` |
| MCP client | `toolbox.py` | Converts MCP tool schemas to Bedrock `toolSpec`s; works over stdio or in-process (tests) |
| Specialists | `agents.py` | Bedrock Converse tool-use loop, limited to an allow-list of tools per agent, max steps, errors returned to the model |
| Supervisor | `copilot.py` | LangGraph graph with JSON routing, step limit, and an `InMemorySaver` checkpointer for per-thread memory |
| Approval | `agents.py`, `cli.py` | Any tool without `read_only_hint` requires the approver callback (interactive y/N in the CLI) |

## Run it

```bash
uv sync --all-packages
cd projects/03-multi-agent-mcp
uv run fleet-agents seed

# Needs Bedrock access (see docs/aws-setup.md)
uv run fleet-agents chat --show-route
```

Example session (illustrative; wording varies by model, data comes from the seeded database):

```text
you> EX-1003 is down. What's wrong and do we have the part?
  route: supervisor -> maintenance -> parts -> respond
copilot> EX-1003 (EX-320, Dallas Highway Project) is down with fault H-214, pump pressure sensor out of range.
         Work order #1 (Critical) is already open. The compatible sensor PS-7781 has 6 units in Memphis, 2-day lead time.
you> Reserve one for that work order.
  [approval needed] Agent wants to run reserve_part with {"part_number": "PS-7781", "quantity": 1, "work_order_id": 1}
  Approve? [y/N] y
copilot> Reserved 1 x PS-7781 against work order #1. 5 remain in stock.
```

### Use the MCP server from Claude Desktop or Cursor

```json
{
  "mcpServers": {
    "fleet-ops": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/ai-projects", "fleet-mcp-server"]
    }
  }
}
```

## Tests

```bash
uv run pytest projects/03-multi-agent-mcp/tests
```

The tests cover the data layer, MCP tool listing with approval hints, tool errors, a real **stdio subprocess**
MCP session, the specialist tool loop, approval allow/deny, tool allow-lists, multi-specialist routing,
memory across turns, and the supervisor step limit.

## Design decisions

- **MCP as the tool boundary.** The same server is used by these agents, Claude Desktop, and Cursor; tools are versioned and tested once.
- **Approval comes from protocol metadata.** The client reads `read_only_hint` from the server instead of keeping its own list, so a new write tool is gated automatically.
- **Specialists can't see the conversation.** The supervisor must write self-contained tasks, which keeps each agent's context small and its behavior testable.
- **Hard limits everywhere.** Max steps for the supervisor and per specialist, so a confused model can't loop forever.
