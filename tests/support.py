from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from clinic_agent.services.scheduling import SchedulingService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PATIENT_ID = 1_000_005  # Ava Garcia
PATIENT_DOB = "1992-07-05"
OTHER_PATIENT_ID = 1_000_006  # Isabella Martinez
OTHER_PATIENT_DOB = "1999-05-16"
STUDIES_PATIENT_ID = 1_000_094  # Zoey Nelson, has studies on file
STUDIES_PATIENT_DOB = "1995-04-10"


def find_future_slot(
    service: SchedulingService, doctor: str = "John Doe", days_ahead: int = 21
) -> tuple[date, datetime]:
    """Return a real, bookable slot from the seeded schedule."""
    today = datetime.now(ZoneInfo(service.settings.timezone)).date()
    for offset in range(1, days_ahead):
        day = today + timedelta(days=offset)
        slots = service.availability_for_doctor(doctor, day)
        if slots:
            return day, slots[0]
    raise AssertionError("The seeded schedule has no future slots")
