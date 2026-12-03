from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from clinic_agent.config import Settings
from clinic_agent.graph import build_graph
from clinic_agent.knowledge import LocalFAQKnowledgeBase
from clinic_agent.services.scheduling import SchedulingService
from tests.fakes import ScriptedChatModel, assistant_message, tool_call
from tests.support import PATIENT_ID, find_future_slot


def _thread() -> dict[str, Any]:
    return {"configurable": {"thread_id": "test-thread"}}


def _local(service: SchedulingService, slot):
    return slot.astimezone(service.zone)


def test_availability_flow(
    settings: Settings, service: SchedulingService, knowledge: LocalFAQKnowledgeBase
) -> None:
    day, _ = find_future_slot(service)
    model = ScriptedChatModel(
        responses=[
            assistant_message(
                tool_calls=[
                    tool_call(
                        "check_doctor_availability",
                        {"doctor_name": "John Doe", "date": day.isoformat()},
                    )
                ]
            ),
            assistant_message("Dr. Doe has open slots that day."),
        ]
    )
    graph = build_graph(settings, service=service, knowledge=knowledge, model=model)

    result = graph.invoke(
        {"messages": [HumanMessage(content="When can I see Dr. Doe?")]}, _thread()
    )

    assert "__interrupt__" not in result
    assert result["messages"][-1].content == "Dr. Doe has open slots that day."
    tool_messages = [m for m in result["messages"] if m.type == "tool"]
    assert "Open slots" in tool_messages[0].content


def test_booking_flow(
    settings: Settings, service: SchedulingService, knowledge: LocalFAQKnowledgeBase
) -> None:
    day, slot = find_future_slot(service)
    local = _local(service, slot)
    model = ScriptedChatModel(
        responses=[
            assistant_message(
                tool_calls=[
                    tool_call(
                        "book_appointment",
                        {
                            "doctor_name": "John Doe",
                            "date": day.isoformat(),
                            "time": local.strftime("%H:%M"),
                            "patient_id": PATIENT_ID,
                        },
                    )
                ]
            ),
            assistant_message("You're booked. See you then!"),
        ]
    )
    graph = build_graph(settings, service=service, knowledge=knowledge, model=model)

    result = graph.invoke({"messages": [HumanMessage(content="Book me with Dr. Doe")]}, _thread())

    assert result["messages"][-1].content == "You're booked. See you then!"
    assert len(service.upcoming(PATIENT_ID, None)) == 1


def test_cancellation_requires_confirmation(
    settings: Settings, service: SchedulingService, knowledge: LocalFAQKnowledgeBase
) -> None:
    day, slot = find_future_slot(service)
    local = _local(service, slot)
    service.book("John Doe", PATIENT_ID, day, local.time())

    model = ScriptedChatModel(
        responses=[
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
    )
    graph = build_graph(settings, service=service, knowledge=knowledge, model=model)
    config = _thread()

    paused = graph.invoke({"messages": [HumanMessage(content="Cancel my appointment")]}, config)

    interrupts = paused["__interrupt__"]
    payload = interrupts[0].value
    assert payload["type"] == "confirmation_required"
    assert payload["actions"][0]["tool"] == "cancel_appointment"
    assert "Cancel" in payload["actions"][0]["summary"]
    assert "date_of_birth" not in payload["actions"][0]["arguments"]
    assert service.upcoming(PATIENT_ID, None)[0].status.value == "booked"

    resumed = graph.invoke(Command(resume=True), config)

    assert resumed["messages"][-1].content == "Your appointment was cancelled."
    assert service.upcoming(PATIENT_ID, None) == []


def test_reschedule_requires_confirmation_and_redacts_dob(
    settings: Settings, service: SchedulingService, knowledge: LocalFAQKnowledgeBase
) -> None:
    day, slot = find_future_slot(service)
    local = _local(service, slot)
    new_slot = service.availability_for_doctor("John Doe", day)[1]
    new_local = _local(service, new_slot)
    service.book("John Doe", PATIENT_ID, day, local.time())

    model = ScriptedChatModel(
        responses=[
            assistant_message(
                tool_calls=[
                    tool_call(
                        "reschedule_appointment",
                        {
                            "patient_id": PATIENT_ID,
                            "doctor_name": "John Doe",
                            "old_date": day.isoformat(),
                            "old_time": local.strftime("%H:%M"),
                            "new_date": day.isoformat(),
                            "new_time": new_local.strftime("%H:%M"),
                            "date_of_birth": "1992-07-05",
                        },
                    )
                ]
            ),
            assistant_message("Moved."),
        ]
    )
    graph = build_graph(settings, service=service, knowledge=knowledge, model=model)
    config = _thread()

    paused = graph.invoke({"messages": [HumanMessage(content="Move my appointment")]}, config)
    action = paused["__interrupt__"][0].value["actions"][0]
    assert action["tool"] == "reschedule_appointment"
    assert "date_of_birth" not in action["arguments"]

    graph.invoke(Command(resume=True), config)
    active = service.upcoming(PATIENT_ID, None)
    assert len(active) == 1
    assert active[0].starts_at == new_slot


def test_declining_keeps_the_appointment(
    settings: Settings, service: SchedulingService, knowledge: LocalFAQKnowledgeBase
) -> None:
    day, slot = find_future_slot(service)
    local = _local(service, slot)
    service.book("John Doe", PATIENT_ID, day, local.time())

    model = ScriptedChatModel(
        responses=[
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
            assistant_message("No problem, I kept your appointment."),
        ]
    )
    graph = build_graph(settings, service=service, knowledge=knowledge, model=model)
    config = _thread()

    graph.invoke({"messages": [HumanMessage(content="Cancel my appointment")]}, config)
    resumed = graph.invoke(Command(resume=False), config)

    assert resumed["messages"][-1].content == "No problem, I kept your appointment."
    assert service.upcoming(PATIENT_ID, None)[0].status.value == "booked"


def test_confirmation_can_be_disabled(
    settings: Settings, service: SchedulingService, knowledge: LocalFAQKnowledgeBase
) -> None:
    relaxed = settings.model_copy(update={"require_confirmation": False})
    day, slot = find_future_slot(service)
    local = _local(service, slot)
    service.book("John Doe", PATIENT_ID, day, local.time())

    model = ScriptedChatModel(
        responses=[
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
            assistant_message("Cancelled."),
        ]
    )
    graph = build_graph(relaxed, service=service, knowledge=knowledge, model=model)

    result = graph.invoke({"messages": [HumanMessage(content="Cancel it")]}, _thread())

    assert "__interrupt__" not in result
    assert service.upcoming(PATIENT_ID, None) == []


def test_unknown_patient_gets_no_records(
    settings: Settings, service: SchedulingService, knowledge: LocalFAQKnowledgeBase
) -> None:
    model = ScriptedChatModel(
        responses=[
            assistant_message(
                tool_calls=[tool_call("check_study_results", {"patient_id": 9_999_999})]
            ),
            assistant_message("I couldn't verify that record."),
        ]
    )
    graph = build_graph(settings, service=service, knowledge=knowledge, model=model)

    result = graph.invoke({"messages": [HumanMessage(content="Check my results")]}, _thread())

    tool_messages = [m for m in result["messages"] if m.type == "tool"]
    assert "couldn't verify" in tool_messages[0].content.lower()
    assert "Ava" not in tool_messages[0].content
