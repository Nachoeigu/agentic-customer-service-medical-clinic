"""FastAPI application: health, chat, catalog, and the WhatsApp webhook."""

from __future__ import annotations

import logging
import secrets
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from html import escape
from importlib.resources import files
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from starlette.concurrency import run_in_threadpool

from clinic_agent import __version__
from clinic_agent.api.schemas import ChatRequest, ChatResponse
from clinic_agent.api.whatsapp import build_whatsapp_router
from clinic_agent.bootstrap import Runtime, create_runtime
from clinic_agent.config import Settings, get_settings
from clinic_agent.messages import last_ai_text
from clinic_agent.models import CatalogEntry, Doctor, Specialization
from clinic_agent.observability import configure_logging

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _console_template() -> str:
    return (files("clinic_agent.api") / "static" / "index.html").read_text(encoding="utf-8")


def _provider_status(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def create_app(
    settings: Settings | None = None,
    *,
    runtime: Runtime | None = None,
    model: Any | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level, json_output=settings.log_json)
        if runtime is not None:
            app.state.runtime = runtime
            yield
            return

        settings.ensure_runtime_dirs()
        connection = sqlite3.connect(settings.checkpoints_path, check_same_thread=False)
        checkpointer = SqliteSaver(connection)
        checkpointer.setup()
        app.state.runtime = create_runtime(settings, model=model, checkpointer=checkpointer)
        try:
            yield
        finally:
            connection.close()

    app = FastAPI(
        title="Clinic Agent API",
        version=__version__,
        description=(
            "Chat endpoint and WhatsApp webhook for the dental clinic's "
            "LangGraph customer-service agent."
        ),
        lifespan=lifespan,
    )

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
        )

    def authorize(
        authorization: Annotated[str | None, Header()] = None,
    ) -> None:
        token = settings.api_token
        if token is None:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing bearer token.")
        if not secrets.compare_digest(
            authorization.removeprefix("Bearer "), token.get_secret_value()
        ):
            raise HTTPException(status_code=401, detail="Invalid bearer token.")

    def get_runtime(request: Request) -> Runtime:
        return request.app.state.runtime

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        template = _console_template().replace("{{clinic_name}}", escape(settings.clinic_name))
        return HTMLResponse(template)

    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["ops"])
    def readyz(request: Request, response: Response) -> dict[str, object]:
        current: Runtime = request.app.state.runtime
        if not current.repository.ping():
            response.status_code = 503
            return {"status": "unavailable"}
        return {"status": "ready", "counts": current.repository.counts()}

    @app.post("/v1/chat", response_model=ChatResponse, tags=["chat"])
    async def chat(
        body: ChatRequest,
        current: Runtime = Depends(get_runtime),
        _: Any = Depends(authorize),
    ) -> ChatResponse:
        thread_id = body.thread_id or str(uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await run_in_threadpool(current.graph.get_state, config)

        if body.confirmation is not None:
            if not snapshot.interrupts:
                raise HTTPException(
                    status_code=409,
                    detail="No action is awaiting confirmation for this conversation.",
                )
            graph_input: Any = Command(resume=body.confirmation)
        else:
            if snapshot.interrupts:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "This conversation is waiting for a confirmation. "
                        "Send confirmation=true or confirmation=false."
                    ),
                )
            graph_input = {"messages": [HumanMessage(content=body.message or "")]}

        try:
            result = await run_in_threadpool(current.graph.invoke, graph_input, config)
        except Exception as exc:
            status = _provider_status(exc)
            if status in {401, 403, 408, 429, 500, 502, 503}:
                logger.error("chat_provider_error status=%s error=%s", status, type(exc).__name__)
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "The language model provider is unavailable. "
                        "Check the provider credentials and try again."
                    ),
                ) from exc
            logger.exception("chat_failed")
            raise
        interrupts = result.get("__interrupt__") or ()
        if interrupts:
            return ChatResponse(
                thread_id=thread_id,
                status="confirmation_required",
                confirmation=dict(interrupts[0].value),
            )
        return ChatResponse(
            thread_id=thread_id,
            status="completed",
            reply=last_ai_text(
                result["messages"], "Sorry, I couldn't complete that request. Please try again."
            ),
        )

    @app.get("/v1/catalog", response_model=list[CatalogEntry], tags=["clinic"])
    def catalog(
        current: Runtime = Depends(get_runtime),
        _: Any = Depends(authorize),
    ) -> list[CatalogEntry]:
        return current.service.catalog

    @app.get("/v1/doctors", response_model=list[Doctor], tags=["clinic"])
    def doctors(
        current: Runtime = Depends(get_runtime),
        specialization: str | None = None,
        _: Any = Depends(authorize),
    ) -> list[Doctor]:
        resolved: Specialization | None = None
        if specialization:
            resolved = Specialization.parse(specialization)
            if resolved is None:
                raise HTTPException(status_code=422, detail="Unknown specialization.")
        return current.service.doctors(resolved)

    app.include_router(build_whatsapp_router(settings))
    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("clinic_agent.api.app:app", host="0.0.0.0", port=8000)  # noqa: S104
