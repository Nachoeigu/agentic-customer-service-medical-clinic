from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest

from clinic_agent.errors import ClinicError, SlotUnavailable, ValidationError
from clinic_agent.repository import ClinicRepository, normalize_name
from clinic_agent.services.scheduling import SchedulingService
from tests.support import PATIENT_ID, find_future_slot


def test_normalize_name() -> None:
    assert normalize_name("  Dr. John   Doe ") == "john doe"
    assert normalize_name("JOHN DOE") == "john doe"


def test_doctor_lookup_is_case_insensitive(repository: ClinicRepository) -> None:
    assert repository.get_doctor("john doe").name == "John Doe"
    assert repository.get_doctor("Dr. Jane Smith").name == "Jane Smith"


def test_unknown_slot_cannot_be_booked(
    repository: ClinicRepository, service: SchedulingService
) -> None:
    _day, slot = find_future_slot(service)
    with pytest.raises(SlotUnavailable):
        repository.book("john-doe", PATIENT_ID, slot + timedelta(minutes=1))


def test_reschedule_to_same_time_is_rejected(repository: ClinicRepository, service) -> None:
    day, slot = find_future_slot(service)
    local_time = slot.astimezone(service.zone).time()
    service.book("John Doe", PATIENT_ID, day, local_time)
    with pytest.raises(ValidationError):
        repository.reschedule("john-doe", PATIENT_ID, slot, slot)


def test_counts_and_ping(repository: ClinicRepository) -> None:
    assert repository.ping() is True
    counts = repository.counts()
    assert set(counts) == {"doctors", "patients", "slots", "appointments", "studies"}


def test_concurrent_reschedules_cannot_double_book(service: SchedulingService) -> None:
    day, first = find_future_slot(service)
    free = service.availability_for_doctor("John Doe", day)
    target_a, target_b = free[1], free[2]
    service.book("John Doe", PATIENT_ID, day, first.astimezone(service.zone).time())

    def move(target) -> str:
        try:
            service.reschedule(
                "John Doe",
                PATIENT_ID,
                day,
                first.astimezone(service.zone).time(),
                day,
                target.astimezone(service.zone).time(),
            )
            return "moved"
        except ClinicError as exc:
            return type(exc).__name__

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(move, [target_a, target_b]))

    assert sorted(results) == ["AppointmentNotFound", "moved"]
    active = [a for a in service.upcoming(PATIENT_ID, None) if a.status.value == "booked"]
    assert len(active) == 1
