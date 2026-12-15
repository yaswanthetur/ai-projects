"""MCP server exposing fleet-operations tools.

Run over stdio with ``fleet-mcp-server`` and connect from any MCP client (this project's agents,
Claude Desktop, Cursor, ...). Read-only tools carry ``read_only_hint=True``; clients use that
annotation to decide which calls need human approval.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from fleet_agents.fleet_db import FleetService

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


def _run(fn: Callable[..., Any], *args: Any) -> Any:
    """Turn business-rule violations into MCP tool errors the calling agent can read and recover from."""
    try:
        return fn(*args)
    except ValueError as err:
        raise ToolError(str(err)) from err


def build_server(service: FleetService | None = None) -> MCPServer:
    service = service or FleetService.from_env()
    server = MCPServer(
        "fleet-ops",
        instructions="Tools for a heavy-equipment fleet: machines, faults, service status, work orders, and parts.",
    )

    @server.tool(annotations=READ_ONLY)
    def list_assets(site: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        """List fleet machines. Optionally filter by jobsite name (partial match) or status: Operating, Idle, Down."""
        return _run(service.list_assets, site, status)

    @server.tool(annotations=READ_ONLY)
    def get_asset(asset_id: str) -> dict[str, Any]:
        """Get one machine by asset ID (e.g. EX-1003): model, site, hours, status, fault code, service due, open work orders."""
        return _run(service.get_asset, asset_id)

    @server.tool(annotations=READ_ONLY)
    def list_work_orders(
        asset_id: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        """List work orders. Defaults to all non-closed orders. Filter by asset ID or status: Open, In Progress, Closed."""
        return _run(service.list_work_orders, asset_id, status)

    @server.tool(annotations=WRITE)
    def create_work_order(
        asset_id: str, description: str, priority: str = "Medium"
    ) -> dict[str, Any]:
        """Create a work order for a machine. Priority: Low, Medium, High, or Critical. Requires human approval."""
        return _run(service.create_work_order, asset_id, description, priority)

    @server.tool(annotations=READ_ONLY)
    def search_parts(query: str, model: str | None = None) -> list[dict[str, Any]]:
        """Search the parts catalog by name or part number, optionally limited to parts compatible with a machine model (e.g. EX-320)."""
        return _run(service.search_parts, query, model)

    @server.tool(annotations=READ_ONLY)
    def check_part_stock(part_number: str) -> dict[str, Any]:
        """Check quantity on hand, warehouse, price, and lead time for a part number."""
        return _run(service.check_part_stock, part_number)

    @server.tool(annotations=WRITE)
    def reserve_part(part_number: str, quantity: int, work_order_id: int) -> dict[str, Any]:
        """Reserve parts from inventory against an existing work order. Requires human approval."""
        return _run(service.reserve_part, part_number, quantity, work_order_id)

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
