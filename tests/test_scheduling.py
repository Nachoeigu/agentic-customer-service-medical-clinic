from __future__ import annotations

from datetime import time, timedelta
from zoneinfo import ZoneInfo

import pytest

from clinic_agent.config import Settings
from clinic_agent.errors import (
    AppointmentNotFound,
    PatientNotFound,
    SlotUnavailable,
    ValidationError,
)
from clinic_agent.models import Specialization
from clinic_agent.repository import ClinicRepository
from clinic_agent.seed import seed_database
from clinic_agent.services.scheduling import SchedulingService
from tests.support import (
    OTHER_PATIENT_ID,
    PATIENT_DOB,
    PATIENT_ID,
    STUDIES_PATIENT_DOB,
    STUDIES_PATIENT_ID,
    find_future_slot,
)


def _local_time(service: SchedulingService, slot) -> time:
    return slot.astimezone(ZoneInfo(service.settings.timezone)).time()


def test_seed_populates_and_is_idempotent(repository: ClinicRepository, settings: Settings) -> None:
    counts = repository.counts()
    assert counts["doctors"] == 10
    assert counts["patients"] == 100
    assert counts["slots"] > 0
    assert seed_database(repository, settings) is False
    assert repository.counts() == counts


def test_catalog_resolution(service: SchedulingService) -> None:
    assert service.resolve_specialization("pedodontist") is Specialization.PEDIATRIC_DENTIST
    assert service.resolve_specialization("general dentist") is Specialization.GENERAL_DENTIST
    with pytest.raises(ValidationError):
        service.resolve_specialization("astrology")


def test_book_then_cancel(service: SchedulingService) -> None:
    day, slot = find_future_slot(service)
    at_time = _local_time(service, slot)

    appointment = service.book("John Doe", PATIENT_ID, day, at_time)
    assert appointment.status.value == "booked"
    assert appointment in service.upcoming(PATIENT_ID, None)
    assert slot not in service.availability_for_doctor("John Doe", day)

    cancelled = service.cancel("John Doe", PATIENT_ID, day, at_time)
    assert cancelled.status.value == "cancelled"
    assert slot in service.availability_for_doctor("John Doe", day)


def test_double_booking_is_rejected(service: SchedulingService) -> None:
    day, slot = find_future_slot(service)
    at_time = _local_time(service, slot)

    service.book("John Doe", PATIENT_ID, day, at_time)
    with pytest.raises(SlotUnavailable):
        service.book("John Doe", OTHER_PATIENT_ID, day, at_time)


def test_same_patient_cannot_hold_two_slots_at_once(service: SchedulingService) -> None:
    day, slot = find_future_slot(service)
    at_time = _local_time(service, slot)
    service.book("John Doe", PATIENT_ID, day, at_time)

    with pytest.raises(SlotUnavailable, match="another appointment"):
        service.book("Emily Johnson", PATIENT_ID, day, at_time)


def test_unknown_patient_is_rejected(service: SchedulingService) -> None:
    day, slot = find_future_slot(service)
    with pytest.raises(PatientNotFound):
        service.book("John Doe", 9_999_999, day, _local_time(service, slot))


def test_identity_verification(repository: ClinicRepository, settings: Settings) -> None:
    verified = settings.model_copy(update={"require_patient_verification": True})
    service = SchedulingService(repository, verified)
    day, slot = find_future_slot(service)
    at_time = _local_time(service, slot)

    with pytest.raises(ValidationError, match="date of birth"):
        service.book("John Doe", PATIENT_ID, day, at_time)

    with pytest.raises(PatientNotFound):
        service.book("John Doe", PATIENT_ID, day, at_time, "1990-01-01")

    appointment = service.book("John Doe", PATIENT_ID, day, at_time, PATIENT_DOB)
    assert appointment.patient_id == PATIENT_ID


def test_reschedule_is_atomic(service: SchedulingService) -> None:
    day, slot_a = find_future_slot(service)
    slot_b = service.availability_for_doctor("John Doe", day)[1]
    slot_c = service.availability_for_doctor("John Doe", day)[2]

    service.book("John Doe", PATIENT_ID, day, _local_time(service, slot_a))
    service.book("John Doe", OTHER_PATIENT_ID, day, _local_time(service, slot_b))

    # The target is taken: the original appointment must survive untouched.
    with pytest.raises(SlotUnavailable):
        service.reschedule(
            "John Doe",
            PATIENT_ID,
            day,
            _local_time(service, slot_a),
            day,
            _local_time(service, slot_b),
        )
    active = [a for a in service.upcoming(PATIENT_ID, None) if a.status.value == "booked"]
    assert len(active) == 1

    moved = service.reschedule(
        "John Doe",
        PATIENT_ID,
        day,
        _local_time(service, slot_a),
        day,
        _local_time(service, slot_c),
    )
    assert moved.starts_at == slot_c
    assert slot_a in service.availability_for_doctor("John Doe", day)


def test_cancel_missing_appointment(service: SchedulingService) -> None:
    day, slot = find_future_slot(service)
    with pytest.raises(AppointmentNotFound):
        service.cancel("John Doe", PATIENT_ID, day, _local_time(service, slot))


def test_past_slots_are_not_bookable(service: SchedulingService) -> None:
    today = service._clock().astimezone(service.zone).date()
    yesterday = today - timedelta(days=1)
    with pytest.raises(SlotUnavailable):
        service.book("John Doe", PATIENT_ID, yesterday, time(10, 0))


def test_specialization_availability(service: SchedulingService) -> None:
    day, _ = find_future_slot(service)
    grouped = service.availability_for_specialization("general_dentist", day)
    assert grouped
    assert all(doctor.specialization is Specialization.GENERAL_DENTIST for doctor in grouped)


def test_results_require_existing_patient(service: SchedulingService) -> None:
    assert service.results(STUDIES_PATIENT_ID, None)
    with pytest.raises(PatientNotFound):
        service.results(9_999_999, None)


def test_other_patient_credentials_do_not_unlock_records(
    repository: ClinicRepository, settings: Settings
) -> None:
    verified = settings.model_copy(update={"require_patient_verification": True})
    service = SchedulingService(repository, verified)
    assert service.results(STUDIES_PATIENT_ID, STUDIES_PATIENT_DOB)
    with pytest.raises(PatientNotFound):
        service.results(STUDIES_PATIENT_ID, PATIENT_DOB)
