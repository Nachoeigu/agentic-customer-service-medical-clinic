"""WhatsApp Cloud API webhook.

Inbound messages are verified with the app secret, routed through the same
graph as every other channel, and answered through the Graph API when
credentials are configured. Signature verification does not require credentials,
which keeps the handler testable.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from collections.abc import Callable
from secrets import compare_digest
from typing import Any

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import PlainTextResponse
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from clinic_agent.bootstrap import Runtime
from clinic_agent.config import Settings
from clinic_agent.messages import last_ai_text

logger = logging.getLogger(__name__)

GRAPH_API_VERSION = "v23.0"
YES_WORDS = frozenset({"yes", "y", "confirm", "ok", "sure"})
NO_WORDS = frozenset({"no", "n", "cancel", "stop"})


def verify_signature(body: bytes, header: str | None, secret: str) -> bool:
    if not header or not header.startswith("sha256="):
        return False
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return compare_digest(f"sha256={digest}", header)


def extract_messages(payload: dict[str, Any]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for message in value.get("messages", []):
                if message.get("type") != "text":
                    continue
                text = message.get("text", {}).get("body", "").strip()
                sender = message.get("from")
                if text and sender:
                    messages.append({"from": sender, "text": text})
    return messages


class WhatsAppClient:
    def __init__(self, settings: Settings) -> None:
        self._token = (
            settings.whatsapp_access_token.get_secret_value()
            if settings.whatsapp_access_token
            else None
        )
        self._phone_id = settings.whatsapp_phone_number_id

    @property
    def configured(self) -> bool:
        return bool(self._token and self._phone_id)

    def send_text(self, to: str, text: str) -> bool:
        if not self.configured:
            logger.info("whatsapp_outbound_not_configured to=%s", to)
            return False
        url = f"https://graph.facebook.com/{GRAPH_API_VERSION}/{self._phone_id}/messages"
        try:
            response = httpx.post(
                url,
                headers={"Authorization": f"Bearer {self._token}"},
                json={
                    "messaging_product": "whatsapp",
                    "to": to,
                    "type": "text",
                    "text": {"body": text[:4_000]},
                },
                timeout=10.0,
            )
            response.raise_for_status()
            return True
        except httpx.HTTPError as exc:
            error_response = getattr(exc, "response", None)
            logger.error(
                "whatsapp_send_failed status=%s", getattr(error_response, "status_code", "?")
            )
            return False


def _confirmation_text(payload: dict[str, Any]) -> str:
    lines = [payload.get("message", "Please confirm this change.")]
    for action in payload.get("actions", []):
        lines.append(f"- {action.get('summary', action.get('tool', 'action'))}")
    lines.append("Reply YES to confirm or NO to cancel.")
    return "\n".join(lines)


def process_message(
    runtime: Runtime,
    settings: Settings,
    sender: str,
    text: str,
    *,
    sender_fn: Callable[[str, str], bool] | None = None,
) -> str | None:
    """Run one inbound WhatsApp message through the graph and send the reply."""
    graph = runtime.graph
    thread_id = f"whatsapp:{sender}"
    config = {"configurable": {"thread_id": thread_id}}

    send = sender_fn or WhatsAppClient(settings).send_text
    snapshot = graph.get_state(config)
    resume: bool | None = None
    if snapshot.interrupts:
        word = text.strip().lower().strip("!.,").split()[0] if text.strip() else ""
        if word in YES_WORDS:
            resume = True
        elif word in NO_WORDS:
            resume = False
        else:
            reply = "Please reply YES to confirm the change or NO to cancel it."
            send(sender, reply)
            return reply

    if resume is not None:
        result = graph.invoke(Command(resume=resume), config)
    else:
        result = graph.invoke({"messages": [HumanMessage(content=text)]}, config)

    interrupts = result.get("__interrupt__") or ()
    if interrupts:
        reply = _confirmation_text(interrupts[0].value)
    else:
        reply = last_ai_text(
            result["messages"], "Sorry, I couldn't complete that request. Please try again."
        )

    send(sender, reply)
    return reply


def build_whatsapp_router(settings: Settings) -> APIRouter:
    router = APIRouter(tags=["whatsapp"])

    @router.get("/webhooks/whatsapp", response_class=PlainTextResponse)
    def verify_webhook(request: Request) -> str:
        params = request.query_params
        expected = settings.whatsapp_verify_token
        if expected is None:
            raise HTTPException(status_code=503, detail="WhatsApp channel is not configured.")
        if params.get("hub.mode") != "subscribe" or not compare_digest(
            params.get("hub.verify_token", ""), expected.get_secret_value()
        ):
            raise HTTPException(status_code=403, detail="Verification failed.")
        return params.get("hub.challenge", "")

    @router.post("/webhooks/whatsapp")
    async def receive_webhook(request: Request, background: BackgroundTasks) -> dict[str, str]:
        body = await request.body()
        secret = settings.whatsapp_app_secret
        if secret is None:
            if not settings.allow_unsigned_webhooks:
                raise HTTPException(
                    status_code=503, detail="WhatsApp webhook secret is not configured."
                )
            logger.warning("whatsapp_webhook_unsigned")
        elif not verify_signature(
            body, request.headers.get("x-hub-signature-256"), secret.get_secret_value()
        ):
            raise HTTPException(status_code=403, detail="Invalid signature.")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON.") from exc

        runtime: Runtime = request.app.state.runtime
        for message in extract_messages(payload):
            background.add_task(
                process_message,
                runtime,
                settings,
                message["from"],
                message["text"],
            )
        return {"status": "ok"}

    return router
