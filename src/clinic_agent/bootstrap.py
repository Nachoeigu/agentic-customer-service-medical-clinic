"""Composition root: wires settings, storage, services, and the graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from clinic_agent.config import Settings, get_settings
from clinic_agent.graph import build_graph
from clinic_agent.knowledge import KnowledgeBase, build_knowledge_base
from clinic_agent.repository import ClinicRepository
from clinic_agent.seed import ensure_seeded
from clinic_agent.services.scheduling import SchedulingService


@dataclass(frozen=True)
class Runtime:
    settings: Settings
    repository: ClinicRepository
    service: SchedulingService
    knowledge: KnowledgeBase
    graph: Any


def create_runtime(
    settings: Settings | None = None,
    *,
    model: BaseChatModel | None = None,
    checkpointer: Any | None = None,
    knowledge: KnowledgeBase | None = None,
) -> Runtime:
    settings = settings or get_settings()
    settings.ensure_runtime_dirs()

    repository = ClinicRepository(settings.database_path)
    repository.initialize()
    ensure_seeded(repository, settings)

    service = SchedulingService(repository, settings)
    resolved_knowledge = knowledge or build_knowledge_base(settings)
    graph = build_graph(
        settings,
        service=service,
        knowledge=resolved_knowledge,
        model=model,
        checkpointer=checkpointer or InMemorySaver(),
    )
    return Runtime(
        settings=settings,
        repository=repository,
        service=service,
        knowledge=resolved_knowledge,
        graph=graph,
    )
