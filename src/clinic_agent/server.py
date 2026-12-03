"""Entry point for LangGraph Studio / langgraph-cli."""

from __future__ import annotations

from clinic_agent.bootstrap import create_runtime

runtime = create_runtime()
graph = runtime.graph
