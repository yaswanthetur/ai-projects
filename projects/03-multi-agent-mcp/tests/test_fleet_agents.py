import json

import pytest
from bedrock_kit import ChatResponse, FakeChat, ToolCall
from fleet_agents.agents import MAINTENANCE, PARTS, run_specialist
from fleet_agents.copilot import FleetCopilot
from fleet_agents.fleet_db import FleetService
from fleet_agents.mcp_server import build_server
from fleet_agents.toolbox import MCPToolbox, stdio_params


@pytest.fixture
def service(tmp_path):
    return FleetService(tmp_path / "fleet.db")


@pytest.fixture
def connect(service):
    """Open the toolbox inside each test: anyio cancel scopes must exit in the task that entered them."""
    return lambda: MCPToolbox(build_server(service))


def tool_use(name, args, call_id="t1"):
    return ChatResponse(text="", tool_calls=[ToolCall(call_id, name, args)])


def route(next_, task=""):
    return json.dumps({"next": next_, "task": task})


async def approve(call):
    return True


async def deny(call):
    return False


# --- data layer -------------------------------------------------------------


def test_service_due_and_faults(service):
    asset = service.get_asset("ex-1003")
    assert asset["status"] == "Down"
    assert asset["fault_description"].startswith("Pump pressure sensor")
    assert asset["service_due"] is True
    assert asset["open_work_orders"][0]["priority"] == "Critical"


def test_part_search_falls_back_to_words(service):
    assert (
        service.search_parts("pressure sensor pump", model="EX-320")[0]["part_number"] == "PS-7781"
    )


def test_reserve_part_validates_stock(service):
    with pytest.raises(ValueError, match="Only 0"):
        service.reserve_part("HP-2209", 1, 1)
    assert service.reserve_part("PS-7781", 2, 1)["remaining"] == 4


# --- MCP server ---------------------------------------------------------------


async def test_mcp_server_lists_tools_with_approval_hints(connect):
    async with connect() as toolbox:
        assert set(toolbox.tools) == {
            "list_assets",
            "get_asset",
            "list_work_orders",
            "create_work_order",
            "search_parts",
            "check_part_stock",
            "reserve_part",
        }
        assert not toolbox.requires_approval("get_asset")
        assert toolbox.requires_approval("create_work_order")
        assert toolbox.requires_approval("reserve_part")
        spec = toolbox.specs(["get_asset"])[0]["toolSpec"]
    assert spec["inputSchema"]["json"]["required"] == ["asset_id"]


async def test_mcp_tool_call_and_error(connect):
    async with connect() as toolbox:
        output, is_error = await toolbox.call("check_part_stock", {"part_number": "PS-7781"})
        assert not is_error and output["quantity_on_hand"] == 6
        output, is_error = await toolbox.call("get_asset", {"asset_id": "NOPE-1"})
    assert is_error and "Unknown asset_id" in str(output)


async def test_mcp_over_stdio_subprocess(tmp_path):
    async with MCPToolbox(stdio_params(str(tmp_path / "fleet.db"))) as toolbox:
        output, is_error = await toolbox.call("list_assets", {"status": "Down"})
    assert not is_error
    assert {a["asset_id"] for a in output["result"]} == {"EX-1003", "WL-2003"}


# --- agents -------------------------------------------------------------------


async def test_specialist_tool_loop(connect):
    llm = FakeChat(
        [tool_use("get_asset", {"asset_id": "EX-1003"}), "- EX-1003 is down with fault H-214"]
    )
    async with connect() as toolbox:
        result = await run_specialist(MAINTENANCE, "Status of EX-1003?", llm, toolbox)

    assert result.output == "- EX-1003 is down with fault H-214"
    assert result.tool_calls == [
        {"tool": "get_asset", "input": {"asset_id": "EX-1003"}, "is_error": False}
    ]
    tool_result = llm.calls[1]["messages"][-1]["content"][0]["toolResult"]
    assert tool_result["status"] == "success"
    assert {t["toolSpec"]["name"] for t in llm.calls[0]["tools"]} == set(MAINTENANCE.tools)


async def test_write_tool_blocked_without_approval(connect, service):
    before = len(service.list_work_orders())
    llm = FakeChat(
        [tool_use("create_work_order", {"asset_id": "EX-1001", "description": "x"}), "Not created."]
    )
    async with connect() as toolbox:
        result = await run_specialist(
            MAINTENANCE, "Create a work order", llm, toolbox, approver=deny
        )

    assert result.tool_calls[0]["is_error"]
    assert len(service.list_work_orders()) == before


async def test_write_tool_runs_with_approval(connect, service):
    llm = FakeChat(
        [
            tool_use("reserve_part", {"part_number": "PS-7781", "quantity": 1, "work_order_id": 1}),
            "Reserved.",
        ]
    )
    async with connect() as toolbox:
        await run_specialist(PARTS, "Reserve one PS-7781 for WO 1", llm, toolbox, approver=approve)
    assert service.check_part_stock("PS-7781")["quantity_on_hand"] == 5


async def test_specialist_cannot_use_other_agents_tools(connect):
    llm = FakeChat(
        [
            tool_use("reserve_part", {"part_number": "PS-7781", "quantity": 1, "work_order_id": 1}),
            "ok",
        ]
    )
    async with connect() as toolbox:
        result = await run_specialist(MAINTENANCE, "task", llm, toolbox, approver=approve)
    assert result.tool_calls[0]["is_error"]


async def test_tool_errors_are_returned_to_the_model(connect):
    llm = FakeChat([tool_use("get_asset", {"asset_id": "XX-9"}), "That asset does not exist."])
    async with connect() as toolbox:
        result = await run_specialist(MAINTENANCE, "Status of XX-9?", llm, toolbox)
    tool_result = llm.calls[1]["messages"][-1]["content"][0]["toolResult"]
    assert tool_result["status"] == "error"
    assert result.output == "That asset does not exist."


# --- supervisor -----------------------------------------------------------------


async def test_supervisor_routes_across_specialists(connect):
    llm = FakeChat(
        [
            route("maintenance", "Get status and fault for EX-1003"),
            tool_use("get_asset", {"asset_id": "EX-1003"}),
            "- EX-1003 down, fault H-214 (pump pressure sensor)",
            route("parts", "Find stock of pump pressure sensor for EX-320"),
            tool_use("search_parts", {"query": "pressure sensor", "model": "EX-320"}),
            "- PS-7781 Pump Pressure Sensor: 6 on hand, 2-day lead time",
            route("finish"),
            "EX-1003 is down with H-214. PS-7781 is in stock (6).",
        ]
    )
    async with connect() as toolbox:
        result = await FleetCopilot(llm, toolbox).ask(
            "Why is EX-1003 down and do we have the part?"
        )

    assert result.route == ["maintenance", "parts"]
    assert "PS-7781" in result.answer
    final_prompt = llm.calls[-1]["messages"][0]["content"][0]["text"]
    assert "6 on hand" in final_prompt


async def test_memory_persists_across_turns(connect):
    llm = FakeChat([route("finish"), "First answer.", route("finish"), "Second answer."])
    async with connect() as toolbox:
        copilot = FleetCopilot(llm, toolbox)
        await copilot.ask("Tell me about EX-1003", thread_id="t1")
        await copilot.ask("Order the part for it", thread_id="t1")

    second_supervisor_prompt = llm.calls[2]["messages"][0]["content"][0]["text"]
    assert "Tell me about EX-1003" in second_supervisor_prompt
    assert "First answer." in second_supervisor_prompt


async def test_supervisor_step_limit(connect):
    llm = FakeChat(
        responder=lambda m, s, t: (
            route("maintenance", "loop") if s and "supervisor" in s else "done"
        )
    )
    async with connect() as toolbox:
        result = await FleetCopilot(llm, toolbox, max_steps=2).ask("loop forever")
    assert result.route == ["maintenance", "maintenance"]
