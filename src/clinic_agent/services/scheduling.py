"""Scheduling rules: identity checks, availability, and appointment changes."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from clinic_agent.catalog import load_catalog
from clinic_agent.config import Settings
from clinic_agent.errors import (
    PatientNotFound,
    SlotUnavailable,
    ValidationError,
)
from clinic_agent.models import (
    Appointment,
    CatalogEntry,
    Doctor,
    Patient,
    Specialization,
    StudyResult,
)
from clinic_agent.repository import ClinicRepository
from clinic_agent.timeutil import now_utc, parse_date, parse_time, to_utc, tzinfo

_VERIFICATION_FAILED = (
    "I couldn't verify that patient record. Please check the ID number and date of birth."
)
_VERIFICATION_REQUIRED = "To protect patient records I need the date of birth as well (YYYY-MM-DD)."


class SchedulingService:
    def __init__(
        self,
        repository: ClinicRepository,
        settings: Settings,
        catalog: list[CatalogEntry] | None = None,
        *,
        clock: Callable[[], datetime] = now_utc,
    ) -> None:
        self.repository = repository
        self.settings = settings
        self.catalog = catalog if catalog is not None else load_catalog(settings.data_dir)
        self._clock = clock
        self._tz = tzinfo(settings.timezone)

    @property
    def zone(self) -> ZoneInfo:
        return self._tz

    # --------------------------------------------------------------- catalog

    def doctors(self, specialization: Specialization | None = None) -> list[Doctor]:
        return self.repository.list_doctors(specialization)

    def resolve_doctor(self, name: str) -> Doctor:
        return self.repository.get_doctor(name)

    def resolve_specialization(self, value: str) -> Specialization:
        specialization = Specialization.parse(value)
        if specialization is None:
            options = ", ".join(member.value for member in Specialization)
            raise ValidationError(f"Unknown specialization. Choose one of: {options}.")
        return specialization

    # ----------------------------------------------------------- verification

    def authenticate(self, patient_id: int, date_of_birth: str | None) -> Patient:
        """Verify identity before disclosing or changing patient data.

        The same generic error is used for "unknown id" and "wrong date of
        birth" so the endpoint cannot be used to enumerate patient records.
        """
        if self.settings.require_patient_verification and not date_of_birth:
            raise ValidationError(_VERIFICATION_REQUIRED)

        patient = self.repository.get_patient(patient_id)
        if patient is None:
            raise PatientNotFound(_VERIFICATION_FAILED)

        if self.settings.require_patient_verification and date_of_birth:
            try:
                supplied = date.fromisoformat(date_of_birth.strip())
            except ValueError as exc:
                raise ValidationError("The date of birth must be written as YYYY-MM-DD.") from exc
            if supplied != patient.birth_date:
                raise PatientNotFound(_VERIFICATION_FAILED)
        return patient

    # ------------------------------------------------------------ availability

    def availability_for_doctor(self, doctor_name: str, day: date) -> list[datetime]:
        doctor = self.resolve_doctor(doctor_name)
        return self._future(self.repository.free_slots(doctor.id, day, self.settings.timezone))

    def availability_for_specialization(
        self, specialization_value: str, day: date
    ) -> dict[Doctor, list[datetime]]:
        specialization = self.resolve_specialization(specialization_value)
        grouped: dict[Doctor, list[datetime]] = {}
        for doctor, slot in self.repository.free_slots_by_specialization(
            specialization, day, self.settings.timezone
        ):
            if slot > self._clock():
                grouped.setdefault(doctor, []).append(slot)
        return grouped

    # --------------------------------------------------------------- mutations

    def book(
        self,
        doctor_name: str,
        patient_id: int,
        day: date,
        at_time: time,
        date_of_birth: str | None = None,
    ) -> Appointment:
        self.authenticate(patient_id, date_of_birth)
        doctor = self.resolve_doctor(doctor_name)
        starts_at = to_utc(day, at_time, self._tz)
        if starts_at <= self._clock():
            raise SlotUnavailable("That time has already passed. Pick a future slot.")
        return self.repository.book(doctor.id, patient_id, starts_at)

    def cancel(
        self,
        doctor_name: str,
        patient_id: int,
        day: date,
        at_time: time,
        date_of_birth: str | None = None,
    ) -> Appointment:
        self.authenticate(patient_id, date_of_birth)
        doctor = self.resolve_doctor(doctor_name)
        return self.repository.cancel(doctor.id, patient_id, to_utc(day, at_time, self._tz))

    def reschedule(
        self,
        doctor_name: str,
        patient_id: int,
        old_day: date,
        old_time: time,
        new_day: date,
        new_time: time,
        date_of_birth: str | None = None,
    ) -> Appointment:
        self.authenticate(patient_id, date_of_birth)
        doctor = self.resolve_doctor(doctor_name)
        new_start = to_utc(new_day, new_time, self._tz)
        if new_start <= self._clock():
            raise SlotUnavailable("The new time has already passed. Pick a future slot.")
        return self.repository.reschedule(
            doctor.id,
            patient_id,
            to_utc(old_day, old_time, self._tz),
            new_start,
        )

    # ---------------------------------------------------------------- read-only

    def upcoming(self, patient_id: int, date_of_birth: str | None) -> list[Appointment]:
        self.authenticate(patient_id, date_of_birth)
        return self.repository.appointments_for_patient(patient_id, upcoming_after=self._clock())

    def results(self, patient_id: int, date_of_birth: str | None) -> list[StudyResult]:
        self.authenticate(patient_id, date_of_birth)
        return self.repository.studies_for_patient(patient_id)

    # ----------------------------------------------------------------- helpers

    def _future(self, slots: list[datetime]) -> list[datetime]:
        now = self._clock()
        return [slot for slot in slots if slot > now]

    def parse_day(self, value: str) -> date:
        return parse_date(value)

    def parse_time(self, value: str) -> time:
        return parse_time(value)
