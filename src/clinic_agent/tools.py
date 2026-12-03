"""LangChain tools exposed to the model.

Tools are thin adapters over :class:`SchedulingService`: they parse dates,
render compact text, and turn domain errors into messages the agent can relay.
Cancellation and rescheduling additionally check that the graph collected an
explicit patient confirmation.
"""

from __future__ import annotations

import logging
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedState

from clinic_agent.config import Settings
from clinic_agent.errors import ActionNotConfirmed, ClinicError
from clinic_agent.formatting import (
    format_appointment,
    format_appointment_list,
    format_catalog,
    format_doctor_availability,
    format_results,
    format_specialization_availability,
)
from clinic_agent.knowledge import KnowledgeBase
from clinic_agent.services.scheduling import SchedulingService
from clinic_agent.timeutil import tzinfo

logger = logging.getLogger(__name__)

GUARDED_TOOL_NAMES = frozenset({"cancel_appointment", "reschedule_appointment"})


def build_tools(
    service: SchedulingService,
    knowledge: KnowledgeBase,
    settings: Settings,
) -> list[BaseTool]:
    zone = tzinfo(settings.timezone)

    def _guard(state: dict, action: str) -> None:
        if settings.require_confirmation and not bool(state.get("approval_granted")):
            raise ActionNotConfirmed(
                f"{action} needs explicit patient confirmation before it can run."
            )

    @tool
    def get_clinic_catalog() -> str:
        """List the clinic's specializations, services, and dentists.

        Use it for questions about what the clinic offers or who works there.
        """
        return format_catalog(service.catalog)

    @tool
    def check_doctor_availability(doctor_name: str, date: str) -> str:
        """List open appointment slots for one dentist on one day.

        Args:
            doctor_name: Full dentist name, for example "John Doe".
            date: Day in YYYY-MM-DD format.
        """
        try:
            day = service.parse_day(date)
            doctor = service.resolve_doctor(doctor_name)
            slots = service.availability_for_doctor(doctor_name, day)
        except ClinicError as exc:
            return str(exc)
        return format_doctor_availability(doctor, day, slots, zone)

    @tool
    def check_specialization_availability(specialization: str, date: str) -> str:
        """List open slots for every dentist in a specialization on one day.

        Args:
            specialization: For example "general_dentist" or "orthodontist".
            date: Day in YYYY-MM-DD format.
        """
        try:
            day = service.parse_day(date)
            resolved = service.resolve_specialization(specialization)
            grouped = service.availability_for_specialization(specialization, day)
        except ClinicError as exc:
            return str(exc)
        return format_specialization_availability(resolved.label, day, grouped, zone)

    @tool
    def book_appointment(
        doctor_name: str,
        date: str,
        time: str,
        patient_id: int,
        date_of_birth: str | None = None,
    ) -> str:
        """Book an appointment. Confirm all details with the patient first.

        Args:
            doctor_name: Full dentist name.
            date: Day in YYYY-MM-DD format.
            time: Start time in HH:MM 24-hour format, on the hour or half hour.
            patient_id: The patient's 7-8 digit clinic ID.
            date_of_birth: Date of birth in YYYY-MM-DD format, when required.
        """
        try:
            appointment = service.book(
                doctor_name,
                patient_id,
                service.parse_day(date),
                service.parse_time(time),
                date_of_birth,
            )
        except ClinicError as exc:
            return str(exc)
        return f"Booked {format_appointment(appointment, zone)} for patient {patient_id}."

    @tool
    def cancel_appointment(
        patient_id: int,
        doctor_name: str,
        date: str,
        time: str,
        state: Annotated[dict, InjectedState],
        date_of_birth: str | None = None,
    ) -> str:
        """Cancel an existing appointment. Requires patient confirmation.

        Args:
            patient_id: The patient's 7-8 digit clinic ID.
            doctor_name: Full dentist name on the appointment.
            date: Appointment day in YYYY-MM-DD format.
            time: Appointment start in HH:MM 24-hour format.
            date_of_birth: Date of birth in YYYY-MM-DD format, when required.
        """
        try:
            _guard(state, "Cancelling an appointment")
            appointment = service.cancel(
                doctor_name,
                patient_id,
                service.parse_day(date),
                service.parse_time(time),
                date_of_birth,
            )
        except ClinicError as exc:
            return str(exc)
        return f"Cancelled {format_appointment(appointment, zone)}."

    @tool
    def reschedule_appointment(
        patient_id: int,
        doctor_name: str,
        old_date: str,
        old_time: str,
        new_date: str,
        new_time: str,
        state: Annotated[dict, InjectedState],
        date_of_birth: str | None = None,
    ) -> str:
        """Move an existing appointment to another slot. Requires confirmation.

        Args:
            patient_id: The patient's 7-8 digit clinic ID.
            doctor_name: Full dentist name on the appointment.
            old_date: Current day in YYYY-MM-DD format.
            old_time: Current start in HH:MM 24-hour format.
            new_date: New day in YYYY-MM-DD format.
            new_time: New start in HH:MM 24-hour format.
            date_of_birth: Date of birth in YYYY-MM-DD format, when required.
        """
        try:
            _guard(state, "Rescheduling an appointment")
            appointment = service.reschedule(
                doctor_name,
                patient_id,
                service.parse_day(old_date),
                service.parse_time(old_time),
                service.parse_day(new_date),
                service.parse_time(new_time),
                date_of_birth,
            )
        except ClinicError as exc:
            return str(exc)
        return (
            f"Moved the appointment to {format_appointment(appointment, zone)} "
            f"(previously {old_date} at {old_time})."
        )

    @tool
    def list_appointments(patient_id: int, date_of_birth: str | None = None) -> str:
        """List a patient's upcoming appointments.

        Args:
            patient_id: The patient's 7-8 digit clinic ID.
            date_of_birth: Date of birth in YYYY-MM-DD format, when required.
        """
        try:
            appointments = service.upcoming(patient_id, date_of_birth)
        except ClinicError as exc:
            return str(exc)
        return format_appointment_list(appointments, zone)

    @tool
    def check_study_results(patient_id: int, date_of_birth: str | None = None) -> str:
        """Report whether a patient's lab studies are ready. Never interpret them.

        Args:
            patient_id: The patient's 7-8 digit clinic ID.
            date_of_birth: Date of birth in YYYY-MM-DD format, when required.
        """
        try:
            results = service.results(patient_id, date_of_birth)
        except ClinicError as exc:
            return str(exc)
        return format_results(patient_id, results)

    @tool
    def search_faq(question: str) -> str:
        """Look up clinic facts: hours, address, parking, insurance, pricing, policies.

        Use it for general questions about the clinic itself. If nothing relevant
        is found, say you do not have that information and offer the phone number.
        """
        entries = knowledge.search(question, limit=3)
        if not entries:
            return (
                "No matching clinic information was found. Offer to connect the patient "
                "with the front desk for that question."
            )
        return "\n\n".join(f"Q: {entry.question}\nA: {entry.answer}" for entry in entries)

    return [
        get_clinic_catalog,
        check_doctor_availability,
        check_specialization_availability,
        book_appointment,
        cancel_appointment,
        reschedule_appointment,
        list_appointments,
        check_study_results,
        search_faq,
    ]
