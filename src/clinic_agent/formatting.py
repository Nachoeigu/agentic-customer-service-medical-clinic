"""Human-readable rendering of domain objects.

Responses stay deliberately compact: they are fed back to the model as tool
output and eventually shown in messaging apps where long walls of text are
unhelpful.
"""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

from clinic_agent.models import Appointment, CatalogEntry, Doctor, StudyResult
from clinic_agent.timeutil import format_day, format_moment, format_time


def doctor_label(doctor: Doctor) -> str:
    return f"Dr. {doctor.name} ({doctor.specialization.label})"


def format_catalog(entries: list[CatalogEntry]) -> str:
    lines = ["Services and team:"]
    for entry in entries:
        names = ", ".join(f"Dr. {doctor.name}" for doctor in entry.doctors)
        lines.append(f"- {entry.specialization.label} ({entry.specialization.value}): {names}")
        if entry.responsibilities:
            lines.append(f"  {' '.join(entry.responsibilities[:2])}")
    return "\n".join(lines)


def format_doctor_availability(
    doctor: Doctor, day: date, slots: list[datetime], tz: ZoneInfo
) -> str:
    header = f"{doctor_label(doctor)} — {format_day(day)}"
    if not slots:
        return f"{header}\nNo open slots. Try another day or ask about the whole team."
    times = ", ".join(format_time(slot, tz) for slot in slots)
    return f"{header}\nOpen slots ({len(slots)}): {times}"


def format_specialization_availability(
    label: str, day: date, grouped: dict[Doctor, list[datetime]], tz: ZoneInfo
) -> str:
    header = f"{label} — {format_day(day)}"
    if not grouped:
        return f"{header}\nNo open slots for this specialty that day."
    lines = [header]
    for doctor, slots in grouped.items():
        times = ", ".join(format_time(slot, tz) for slot in slots)
        lines.append(f"- Dr. {doctor.name}: {times}")
    return "\n".join(lines)


def format_appointment(appointment: Appointment, tz: ZoneInfo) -> str:
    return (
        f"appointment #{appointment.id} with {doctor_label(appointment.doctor)} on "
        f"{format_moment(appointment.starts_at, tz)}"
    )


def format_appointment_list(appointments: list[Appointment], tz: ZoneInfo) -> str:
    if not appointments:
        return "There are no upcoming appointments."
    return "\n".join(
        f"- #{appointment.id}: Dr. {appointment.doctor.name} — "
        f"{format_moment(appointment.starts_at, tz)}"
        for appointment in appointments
    )


def format_results(patient_id: int, results: list[StudyResult]) -> str:
    if not results:
        return f"Patient {patient_id} has no studies on file."
    lines = [f"Studies for patient {patient_id}:"]
    for result in results:
        status = "ready" if result.ready else "not ready yet"
        lines.append(f"- {result.study}: {status}")
    return "\n".join(lines)


def describe_action(name: str, arguments: dict[str, object]) -> str:
    """One-sentence description of a guarded tool call, without DOB."""
    doctor = arguments.get("doctor_name", "the doctor")
    patient = arguments.get("patient_id", "this patient")
    if name == "cancel_appointment":
        return (
            f"Cancel {patient}'s appointment with {doctor} on "
            f"{arguments.get('date')} at {arguments.get('time')}."
        )
    if name == "reschedule_appointment":
        return (
            f"Move {patient}'s appointment with {doctor} from "
            f"{arguments.get('old_date')} {arguments.get('old_time')} to "
            f"{arguments.get('new_date')} {arguments.get('new_time')}."
        )
    return f"Run {name}."
