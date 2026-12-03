"""Idempotent demo-data seeding.

The 2024 repository shipped a CSV whose dates had already expired. Availability
is now generated relative to the day the database is created, so a fresh clone
always has bookable slots.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta
from pathlib import Path

from clinic_agent.catalog import load_catalog
from clinic_agent.config import Settings, get_settings
from clinic_agent.models import Doctor, Patient, StudyResult
from clinic_agent.observability import configure_logging
from clinic_agent.repository import ClinicRepository
from clinic_agent.timeutil import tzinfo

WEEKDAY_HOURS = (time(8, 0), time(17, 0))
SATURDAY_HOURS = (time(9, 0), time(13, 0))
LUNCH_BREAK = (time(12, 0), time(13, 0))
SLOT_MINUTES = 30
DEFAULT_DAYS = 30


def _iter_slots(start_day: date, days: int, tz_name: str) -> Iterator[datetime]:
    zone = tzinfo(tz_name)
    for offset in range(days):
        day = start_day + timedelta(days=offset)
        if day.weekday() == 6:  # Sunday
            continue
        opening, closing = SATURDAY_HOURS if day.weekday() == 5 else WEEKDAY_HOURS
        cursor = datetime.combine(day, opening, tzinfo=zone)
        end = datetime.combine(day, closing, tzinfo=zone)
        while cursor < end:
            local_time = cursor.time()
            if day.weekday() < 5 and LUNCH_BREAK[0] <= local_time < LUNCH_BREAK[1]:
                cursor += timedelta(minutes=SLOT_MINUTES)
                continue
            yield cursor
            cursor += timedelta(minutes=SLOT_MINUTES)


def load_patients(path: Path) -> list[Patient]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            Patient(
                id=int(row["id_number"]),
                name=row["name"],
                location=row.get("location") or None,
                age=int(row["age"]) if row.get("age") else None,
                birth_date=date.fromisoformat(row["birth_date"]),
                sex=row.get("sex") or None,
            )
            for row in csv.DictReader(handle)
        ]


def load_studies(path: Path) -> list[StudyResult]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            StudyResult(
                patient_id=int(row["patient_id"]),
                study=row["medical_study"],
                ready=row["is_available"].strip().lower() == "true",
            )
            for row in csv.DictReader(handle)
        ]


def seed_database(
    repository: ClinicRepository, settings: Settings, *, days: int = DEFAULT_DAYS
) -> bool:
    """Populate an empty database. Returns True when seeding actually ran."""
    repository.initialize()
    if repository.counts()["doctors"] > 0:
        return False

    entries = load_catalog(settings.data_dir)
    doctors: list[Doctor] = [doctor for entry in entries for doctor in entry.doctors]
    repository.replace_catalog(doctors)
    repository.replace_patients(load_patients(settings.data_dir / "patients.csv"))
    repository.replace_studies(load_studies(settings.data_dir / "studies.csv"))

    start_day = datetime.now(tzinfo(settings.timezone)).date()
    repository.add_slots(
        (doctor.id, slot)
        for doctor in doctors
        for slot in _iter_slots(start_day, days, settings.timezone)
    )
    return True


def ensure_seeded(repository: ClinicRepository, settings: Settings) -> bool:
    settings.ensure_runtime_dirs()
    return seed_database(repository, settings)


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the clinic database with demo data.")
    parser.add_argument("--reset", action="store_true", help="Delete the existing database first.")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="Days of availability.")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, json_output=settings.log_json)
    settings.ensure_runtime_dirs()

    if args.reset:
        for suffix in ("", "-wal", "-shm"):
            sidecar = settings.database_path.with_name(settings.database_path.name + suffix)
            sidecar.unlink(missing_ok=True)

    repository = ClinicRepository(settings.database_path)
    seeded = seed_database(repository, settings, days=args.days)
    counts = repository.counts()
    print(
        f"{'Seeded' if seeded else 'Database already populated'} at {settings.database_path} "
        f"({counts['doctors']} doctors, {counts['patients']} patients, {counts['slots']} slots)"
    )


if __name__ == "__main__":
    main()
