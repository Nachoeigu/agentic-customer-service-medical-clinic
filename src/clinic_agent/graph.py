r"""LangGraph workflow.

    START -> agent -> (tools <-> agent)
                   --> confirm -> tools (approved) / agent (declined)

The ``confirm`` node uses ``interrupt()`` so a cancellation or reschedule can
only run after a human explicitly approves it, no matter which channel is in
use.
"""

from __future__ import annotations

import logging
from typing import Any, NotRequired

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from clinic_agent.config import Settings, get_settings
from clinic_agent.formatting import describe_action
from clinic_agent.knowledge import KnowledgeBase, build_knowledge_base
from clinic_agent.llm import build_chat_model
from clinic_agent.prompts import build_system_prompt
from clinic_agent.repository import ClinicRepository
from clinic_agent.seed import ensure_seeded
from clinic_agent.services.scheduling import SchedulingService
from clinic_agent.tools import GUARDED_TOOL_NAMES, build_tools

logger = logging.getLogger(__name__)


class AgentState(MessagesState):
    approval_granted: NotRequired[bool]


def _tool_calls(message: Any) -> list[dict[str, Any]]:
    calls = getattr(message, "tool_calls", None)
    return list(calls) if calls else []


def _public_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in arguments.items() if key != "date_of_birth"}


def build_graph(
    settings: Settings | None = None,
    *,
    service: SchedulingService | None = None,
    knowledge: KnowledgeBase | None = None,
    model: BaseChatModel | None = None,
    checkpointer: Any | None = None,
) -> CompiledStateGraph:
    settings = settings or get_settings()
    if service is None:
        settings.ensure_runtime_dirs()
        repository = ClinicRepository(settings.database_path)
        repository.initialize()
        ensure_seeded(repository, settings)
        service = SchedulingService(repository, settings)
    knowledge = knowledge or build_knowledge_base(settings)

    tools = build_tools(service, knowledge, settings)
    tool_node = ToolNode(tools, handle_tool_errors=True)
    chat_model = (model or build_chat_model(settings)).bind_tools(tools)

    def call_model(state: AgentState) -> dict[str, Any]:
        system = SystemMessage(content=build_system_prompt(settings))
        response = chat_model.invoke([system, *state["messages"]])
        return {"messages": [response], "approval_granted": False}

    def route_after_agent(state: AgentState) -> str:
        calls = _tool_calls(state["messages"][-1])
        if not calls:
            return END
        guarded = any(call["name"] in GUARDED_TOOL_NAMES for call in calls)
        if settings.require_confirmation and guarded and not state.get("approval_granted"):
            return "confirm"
        return "tools"

    def confirm_action(state: AgentState) -> dict[str, Any]:
        calls = _tool_calls(state["messages"][-1])
        guarded = [call for call in calls if call["name"] in GUARDED_TOOL_NAMES]
        payload = {
            "type": "confirmation_required",
            "message": "Please confirm this change.",
            "actions": [
                {
                    "tool": call["name"],
                    "summary": describe_action(call["name"], call["args"]),
                    "arguments": _public_arguments(call["args"]),
                }
                for call in guarded
            ],
        }
        decision = interrupt(payload)
        approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
        if approved:
            logger.info("guarded_action_approved tools=%s", ",".join(c["name"] for c in calls))
            return {"approval_granted": True}

        logger.info("guarded_action_declined tools=%s", ",".join(c["name"] for c in calls))
        declines = [
            ToolMessage(
                content=(
                    "The patient declined this change. Acknowledge it and do not "
                    "retry unless they ask again."
                ),
                tool_call_id=str(call.get("id") or ""),
                name=call["name"],
            )
            for call in calls
        ]
        return {"messages": declines, "approval_granted": False}

    def route_after_confirm(state: AgentState) -> str:
        return "tools" if state.get("approval_granted") else "agent"

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)
    workflow.add_node("confirm", confirm_action)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "confirm": "confirm", END: END},
    )
    workflow.add_edge("tools", "agent")
    workflow.add_conditional_edges(
        "confirm",
        route_after_confirm,
        {"tools": "tools", "agent": "agent"},
    )

    return workflow.compile(checkpointer=checkpointer or InMemorySaver())
