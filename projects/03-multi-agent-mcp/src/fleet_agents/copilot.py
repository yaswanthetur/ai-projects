"""Supervisor graph: route a request across specialists, then synthesize one answer.

Conversation history persists per ``thread_id`` through a LangGraph checkpointer, so follow-up
questions ("order the part for it") resolve against earlier turns.
"""

from __future__ import annotations

import asyncio
import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from bedrock_kit import ChatModel, extract_json, user_message
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from fleet_agents.agents import SPECIALISTS, Approver, deny_all, run_specialist
from fleet_agents.toolbox import MCPToolbox


class CopilotState(TypedDict, total=False):
    history: Annotated[list[dict[str, str]], operator.add]
    question: str
    findings: list[dict[str, Any]]
    next: str
    task: str
    steps: int
    answer: str


@dataclass
class CopilotResult:
    answer: str
    route: list[str]
    findings: list[dict[str, Any]] = field(default_factory=list)


def _supervisor_system() -> str:
    roster = "\n".join(f'- "{s.name}": {s.description}' for s in SPECIALISTS.values())
    return f"""You are the supervisor of a fleet-operations copilot. You delegate to specialists:
{roster}

Given the conversation, the latest request, and findings so far, choose the next step.
Return JSON only: {{"next": "<specialist name or finish>", "task": "<self-contained instruction with any IDs from context>"}}
- Delegate one specialist at a time. Include every relevant ID and detail in the task; specialists cannot see the conversation.
- Choose "finish" once the findings are enough to answer, or if no specialist can help."""


RESPOND_SYSTEM = """You are a fleet-operations copilot. Write the final reply to the user from the specialists' findings.
Be concise and specific: asset IDs, part numbers, quantities, lead times, work order numbers.
State clearly which actions were performed and which were not (for example, declined by the user).
Do not invent facts that are not in the findings."""


def _format_history(history: list[dict[str, str]], limit: int = 8) -> str:
    return "\n".join(f"{h['role']}: {h['content']}" for h in history[-limit:]) or "(none)"


def _format_findings(findings: list[dict[str, Any]]) -> str:
    return (
        "\n\n".join(f"[{f['agent']}] task: {f['task']}\n{f['output']}" for f in findings)
        or "(none yet)"
    )


class FleetCopilot:
    def __init__(
        self, llm: ChatModel, toolbox: MCPToolbox, approver: Approver = deny_all, max_steps: int = 4
    ):
        self.llm = llm
        self.toolbox = toolbox
        self.approver = approver
        self.max_steps = max_steps
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(CopilotState)
        graph.add_node("supervisor", self._supervisor)
        graph.add_node("respond", self._respond)
        for name in SPECIALISTS:
            graph.add_node(name, self._specialist_node(name))
            graph.add_edge(name, "supervisor")
        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges(
            "supervisor",
            lambda s: s["next"] if s["next"] in SPECIALISTS else "respond",
            [*SPECIALISTS, "respond"],
        )
        graph.add_edge("respond", END)
        return graph.compile(checkpointer=InMemorySaver())

    async def _supervisor(self, state: CopilotState) -> CopilotState:
        steps = state.get("steps", 0)
        if steps >= self.max_steps:
            return {"next": "finish"}
        prompt = (
            f"Conversation so far:\n{_format_history(state.get('history', [])[:-1])}\n\n"
            f"Latest request: {state['question']}\n\nFindings:\n{_format_findings(state.get('findings', []))}"
        )
        response = await asyncio.to_thread(
            self.llm.converse, [user_message(prompt)], system=_supervisor_system(), max_tokens=400
        )
        try:
            decision = extract_json(response.text)
            nxt, task = (
                str(decision.get("next", "finish")).lower(),
                str(decision.get("task", state["question"])),
            )
        except (ValueError, AttributeError):
            nxt, task = "finish", ""
        return {"next": nxt, "task": task, "steps": steps + 1}

    def _specialist_node(self, name: str):
        async def node(state: CopilotState) -> CopilotState:
            result = await run_specialist(
                SPECIALISTS[name], state["task"], self.llm, self.toolbox, self.approver
            )
            finding = {
                "agent": name,
                "task": state["task"],
                "output": result.output,
                "tool_calls": result.tool_calls,
            }
            return {"findings": state.get("findings", []) + [finding]}

        return node

    async def _respond(self, state: CopilotState) -> CopilotState:
        prompt = (
            f"Conversation so far:\n{_format_history(state.get('history', [])[:-1])}\n\n"
            f"User request: {state['question']}\n\nSpecialist findings:\n{_format_findings(state.get('findings', []))}"
        )
        response = await asyncio.to_thread(
            self.llm.converse, [user_message(prompt)], system=RESPOND_SYSTEM, max_tokens=700
        )
        answer = response.text.strip()
        return {"answer": answer, "history": [{"role": "assistant", "content": answer}]}

    async def ask(self, question: str, thread_id: str = "default") -> CopilotResult:
        state = await self.graph.ainvoke(
            {
                "question": question,
                "findings": [],
                "steps": 0,
                "history": [{"role": "user", "content": question}],
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        findings = state.get("findings", [])
        return CopilotResult(
            answer=state["answer"], route=[f["agent"] for f in findings], findings=findings
        )
