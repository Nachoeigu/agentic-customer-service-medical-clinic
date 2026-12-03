from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr

from clinic_agent.api.app import create_app
from clinic_agent.api.whatsapp import process_message, verify_signature
from clinic_agent.bootstrap import Runtime, create_runtime
from clinic_agent.config import Settings
from clinic_agent.knowledge import LocalFAQKnowledgeBase
from tests.fakes import FailingChatModel, ScriptedChatModel, assistant_message, tool_call
from tests.support import PATIENT_ID, find_future_slot


def make_runtime(
    settings: Settings,
    *,
    responses: list[Any] | None = None,
    knowledge: LocalFAQKnowledgeBase | None = None,
) -> Runtime:
    return create_runtime(
        settings,
        model=ScriptedChatModel(
            responses=responses or [assistant_message("Hello from the clinic.")]
        ),
        checkpointer=InMemorySaver(),
        knowledge=knowledge,
    )


def test_provider_failure_returns_503(settings: Settings) -> None:
    runtime = create_runtime(settings, model=FailingChatModel(), checkpointer=InMemorySaver())
    app = create_app(settings, runtime=runtime)
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"message": "Hello"})
        assert response.status_code == 503
        assert "provider" in response.json()["detail"].lower()


def test_root_serves_the_chat_console(settings: Settings) -> None:
    app = create_app(settings, runtime=make_runtime(settings))
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "Clinic assistant" in response.text
        assert "Ovide Dental Clinic" in response.text


def test_health_and_readiness(settings: Settings) -> None:
    app = create_app(settings, runtime=make_runtime(settings))
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["counts"]["doctors"] == 10


def test_chat_returns_reply(settings: Settings) -> None:
    app = create_app(settings, runtime=make_runtime(settings))
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"message": "Hello"})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "completed"
        assert body["reply"] == "Hello from the clinic."
        assert body["thread_id"]


def test_confirmation_without_pending_action_is_rejected(settings: Settings) -> None:
    app = create_app(settings, runtime=make_runtime(settings))
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"thread_id": str(uuid4()), "confirmation": True})
        assert response.status_code == 409


def test_confirmation_roundtrip(settings: Settings) -> None:
    model = ScriptedChatModel(responses=[assistant_message("placeholder")])
    runtime = create_runtime(settings, model=model, checkpointer=InMemorySaver())
    day, slot = find_future_slot(runtime.service)
    local = slot.astimezone(runtime.service.zone)
    runtime.service.book("John Doe", PATIENT_ID, day, local.time())
    model.responses = [
        assistant_message(
            tool_calls=[
                tool_call(
                    "cancel_appointment",
                    {
                        "patient_id": PATIENT_ID,
                        "doctor_name": "John Doe",
                        "date": day.isoformat(),
                        "time": local.strftime("%H:%M"),
                    },
                )
            ]
        ),
        assistant_message("Your appointment was cancelled."),
    ]

    app = create_app(settings, runtime=runtime)
    with TestClient(app) as client:
        first = client.post("/v1/chat", json={"message": "Cancel my appointment"})
        assert first.status_code == 200
        body = first.json()
        assert body["status"] == "confirmation_required"
        assert body["confirmation"]["actions"][0]["tool"] == "cancel_appointment"
        thread_id = body["thread_id"]

        blocked = client.post(
            "/v1/chat", json={"thread_id": thread_id, "message": "Actually, change my mind"}
        )
        assert blocked.status_code == 409

        confirmed = client.post("/v1/chat", json={"thread_id": thread_id, "confirmation": True})
        assert confirmed.status_code == 200
        assert confirmed.json()["reply"] == "Your appointment was cancelled."


def test_chat_requires_bearer_token_when_configured(settings: Settings) -> None:
    secured = settings.model_copy(update={"api_token": SecretStr("s3cret")})
    app = create_app(secured, runtime=make_runtime(secured))
    with TestClient(app) as client:
        assert client.post("/v1/chat", json={"message": "Hi"}).status_code == 401
        bad = client.post(
            "/v1/chat", json={"message": "Hi"}, headers={"Authorization": "Bearer nope"}
        )
        assert bad.status_code == 401
        good = client.post(
            "/v1/chat", json={"message": "Hi"}, headers={"Authorization": "Bearer s3cret"}
        )
        assert good.status_code == 200
        assert client.get("/v1/catalog").status_code == 401
        assert client.get("/v1/doctors").status_code == 401
        headers = {"Authorization": "Bearer s3cret"}
        assert client.get("/v1/catalog", headers=headers).status_code == 200
        assert client.get("/v1/doctors", headers=headers).status_code == 200


def test_arbitrary_thread_ids_are_rejected(settings: Settings) -> None:
    app = create_app(settings, runtime=make_runtime(settings))
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"thread_id": "user-123", "message": "Hi"})
        assert response.status_code == 422


def test_unsigned_webhook_is_refused_by_default(settings: Settings) -> None:
    app = create_app(settings, runtime=make_runtime(settings))
    body = json.dumps({"entry": []}).encode()
    with TestClient(app) as client:
        response = client.post("/webhooks/whatsapp", content=body)
        assert response.status_code == 503


def test_unsigned_webhook_can_be_enabled_for_local_development(settings: Settings) -> None:
    relaxed = settings.model_copy(update={"allow_unsigned_webhooks": True})
    app = create_app(relaxed, runtime=make_runtime(relaxed))
    body = json.dumps({"entry": []}).encode()
    with TestClient(app) as client:
        response = client.post("/webhooks/whatsapp", content=body)
        assert response.status_code == 200


def test_catalog_and_doctors(settings: Settings) -> None:
    app = create_app(settings, runtime=make_runtime(settings))
    with TestClient(app) as client:
        catalog = client.get("/v1/catalog")
        assert catalog.status_code == 200
        assert len(catalog.json()) == 7

        doctors = client.get("/v1/doctors", params={"specialization": "general_dentist"})
        assert doctors.status_code == 200
        assert {doctor["name"] for doctor in doctors.json()} == {"John Doe", "Emily Johnson"}

        invalid = client.get("/v1/doctors", params={"specialization": "astrology"})
        assert invalid.status_code == 422


def test_whatsapp_verification(settings: Settings) -> None:
    configured = settings.model_copy(update={"whatsapp_verify_token": SecretStr("verify-me")})
    app = create_app(configured, runtime=make_runtime(configured))
    with TestClient(app) as client:
        ok = client.get(
            "/webhooks/whatsapp",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "verify-me",
                "hub.challenge": "challenge-123",
            },
        )
        assert ok.status_code == 200
        assert ok.text == "challenge-123"

        denied = client.get(
            "/webhooks/whatsapp",
            params={"hub.mode": "subscribe", "hub.verify_token": "wrong", "hub.challenge": "x"},
        )
        assert denied.status_code == 403

    unconfigured = create_app(settings, runtime=make_runtime(settings))
    with TestClient(unconfigured) as client:
        assert (
            client.get(
                "/webhooks/whatsapp",
                params={"hub.mode": "subscribe", "hub.verify_token": "x", "hub.challenge": "x"},
            ).status_code
            == 503
        )


def test_signature_verification() -> None:
    body = b'{"hello":"world"}'
    secret = "app-secret"
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    assert verify_signature(body, f"sha256={digest}", secret)
    assert not verify_signature(body, f"sha256={digest}", "other")
    assert not verify_signature(body, None, secret)


def test_signed_webhook_is_accepted(settings: Settings) -> None:
    configured = settings.model_copy(
        update={
            "whatsapp_app_secret": SecretStr("app-secret"),
            "whatsapp_verify_token": SecretStr("verify"),
        }
    )
    runtime = make_runtime(configured, responses=[assistant_message("Hi! How can I help?")])
    app = create_app(configured, runtime=runtime)
    payload = {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {"from": "15550001111", "type": "text", "text": {"body": "hello"}}
                            ]
                        }
                    }
                ]
            }
        ]
    }
    body = json.dumps(payload).encode()
    digest = hmac.new(b"app-secret", body, hashlib.sha256).hexdigest()

    with TestClient(app) as client:
        invalid = client.post(
            "/webhooks/whatsapp", content=body, headers={"x-hub-signature-256": "sha256=bad"}
        )
        assert invalid.status_code == 403

        accepted = client.post(
            "/webhooks/whatsapp", content=body, headers={"x-hub-signature-256": f"sha256={digest}"}
        )
        assert accepted.status_code == 200
        assert accepted.json() == {"status": "ok"}


def test_process_message_sends_reply(settings: Settings) -> None:
    runtime = make_runtime(settings, responses=[assistant_message("Hi there!")])
    sent: list[tuple[str, str]] = []

    reply = process_message(
        runtime,
        settings,
        "15550001111",
        "hello",
        sender_fn=lambda to, text: bool(sent.append((to, text))) or True,
    )

    assert reply == "Hi there!"
    assert sent == [("15550001111", "Hi there!")]
