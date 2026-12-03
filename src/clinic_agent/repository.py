"""SQLite persistence layer.

The original project mutated a shared CSV file, which lost data under
concurrent requests and could cancel an appointment while failing to create its
replacement. This layer uses SQLite with foreign keys, partial unique indexes,
and one transaction per operation. Database-level constraints make double
bookings impossible even with multiple workers.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

from clinic_agent.errors import (
    AppointmentNotFound,
    DoctorNotFound,
    SlotUnavailable,
    ValidationError,
)
from clinic_agent.models import (
    Appointment,
    AppointmentStatus,
    Doctor,
    Patient,
    Specialization,
    StudyResult,
)
from clinic_agent.timeutil import day_bounds_utc, from_storage, to_storage

SCHEMA = """
CREATE TABLE IF NOT EXISTS doctors (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    name_key        TEXT NOT NULL UNIQUE,
    specialization  TEXT NOT NULL,
    license_number  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patients (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    location    TEXT,
    age         INTEGER,
    birth_date  TEXT NOT NULL,
    sex         TEXT
);

CREATE TABLE IF NOT EXISTS slots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doctor_id   TEXT NOT NULL REFERENCES doctors(id) ON DELETE CASCADE,
    starts_at   TEXT NOT NULL,
    UNIQUE (doctor_id, starts_at)
);

CREATE TABLE IF NOT EXISTS appointments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    slot_id     INTEGER NOT NULL REFERENCES slots(id),
    patient_id  INTEGER NOT NULL REFERENCES patients(id),
    starts_at   TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'booked'
                CHECK (status IN ('booked', 'cancelled')),
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_slots_starts_at ON slots(starts_at);
CREATE UNIQUE INDEX IF NOT EXISTS ux_appointments_active_slot
    ON appointments(slot_id) WHERE status = 'booked';
CREATE UNIQUE INDEX IF NOT EXISTS ux_appointments_active_patient_time
    ON appointments(patient_id, starts_at) WHERE status = 'booked';

CREATE TABLE IF NOT EXISTS studies (
    patient_id    INTEGER NOT NULL REFERENCES patients(id),
    study         TEXT NOT NULL,
    is_available  INTEGER NOT NULL CHECK (is_available IN (0, 1)),
    PRIMARY KEY (patient_id, study)
);
"""

_APPOINTMENT_SELECT = """
SELECT a.id, a.starts_at, a.patient_id, a.status,
       d.id AS doctor_id, d.name AS doctor_name,
       d.specialization, d.license_number
FROM appointments a
JOIN slots s ON s.id = a.slot_id
JOIN doctors d ON d.id = s.doctor_id
"""


def normalize_name(name: str) -> str:
    return " ".join(name.strip().lower().removeprefix("dr.").split())


class ClinicRepository:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ seed

    def replace_catalog(self, doctors: Iterable[Doctor]) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM doctors")
            conn.executemany(
                "INSERT INTO doctors (id, name, name_key, specialization, license_number)"
                " VALUES (?, ?, ?, ?, ?)",
                [
                    (d.id, d.name, normalize_name(d.name), d.specialization.value, d.license_number)
                    for d in doctors
                ],
            )

    def replace_patients(self, patients: Iterable[Patient]) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM patients")
            conn.executemany(
                "INSERT INTO patients (id, name, location, age, birth_date, sex)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        p.id,
                        p.name,
                        p.location,
                        p.age,
                        p.birth_date.isoformat(),
                        p.sex,
                    )
                    for p in patients
                ],
            )

    def replace_studies(self, results: Iterable[StudyResult]) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM studies")
            conn.executemany(
                "INSERT INTO studies (patient_id, study, is_available) VALUES (?, ?, ?)",
                [(r.patient_id, r.study, int(r.ready)) for r in results],
            )

    def add_slots(self, slots: Iterable[tuple[str, datetime]]) -> None:
        with self.connect() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO slots (doctor_id, starts_at) VALUES (?, ?)",
                [(doctor_id, to_storage(starts_at)) for doctor_id, starts_at in slots],
            )

    # --------------------------------------------------------------- doctors

    def list_doctors(self, specialization: Specialization | None = None) -> list[Doctor]:
        query = "SELECT * FROM doctors"
        params: list[str] = []
        if specialization is not None:
            query += " WHERE specialization = ?"
            params.append(specialization.value)
        query += " ORDER BY specialization, name"
        with self.connect() as conn:
            return [self._doctor(row) for row in conn.execute(query, params)]

    def get_doctor(self, name: str) -> Doctor:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM doctors WHERE name_key = ?", (normalize_name(name),)
            ).fetchone()
        if row is None:
            raise DoctorNotFound(
                "I couldn't find a practitioner with that name. Ask me for the team list."
            )
        return self._doctor(row)

    # ------------------------------------------------------------ availability

    def free_slots(self, doctor_id: str, day: date, tz_name: str) -> list[datetime]:
        from zoneinfo import ZoneInfo

        start, end = day_bounds_utc(day, ZoneInfo(tz_name))
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT s.starts_at
                FROM slots s
                LEFT JOIN appointments a
                    ON a.slot_id = s.id AND a.status = 'booked'
                WHERE s.doctor_id = ? AND s.starts_at >= ? AND s.starts_at < ?
                  AND a.id IS NULL
                ORDER BY s.starts_at
                """,
                (doctor_id, to_storage(start), to_storage(end)),
            )
            return [from_storage(row["starts_at"]) for row in rows]

    def free_slots_by_specialization(
        self, specialization: Specialization, day: date, tz_name: str
    ) -> list[tuple[Doctor, datetime]]:
        from zoneinfo import ZoneInfo

        start, end = day_bounds_utc(day, ZoneInfo(tz_name))
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT s.starts_at, d.*
                FROM slots s
                JOIN doctors d ON d.id = s.doctor_id
                LEFT JOIN appointments a
                    ON a.slot_id = s.id AND a.status = 'booked'
                WHERE d.specialization = ? AND s.starts_at >= ? AND s.starts_at < ?
                  AND a.id IS NULL
                ORDER BY d.name, s.starts_at
                """,
                (specialization.value, to_storage(start), to_storage(end)),
            )
            return [(self._doctor(row), from_storage(row["starts_at"])) for row in rows]

    # ------------------------------------------------------------- patients

    def get_patient(self, patient_id: int) -> Patient | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        return self._patient(row) if row else None

    def studies_for_patient(self, patient_id: int) -> list[StudyResult]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT patient_id, study, is_available FROM studies"
                " WHERE patient_id = ? ORDER BY study",
                (patient_id,),
            ).fetchall()
        return [
            StudyResult(
                patient_id=row["patient_id"], study=row["study"], ready=bool(row["is_available"])
            )
            for row in rows
        ]

    # ---------------------------------------------------------- appointments

    def book(self, doctor_id: str, patient_id: int, starts_at: datetime) -> Appointment:
        stored = to_storage(starts_at)
        now = to_storage(datetime.now(UTC))
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            slot = conn.execute(
                "SELECT id FROM slots WHERE doctor_id = ? AND starts_at = ?",
                (doctor_id, stored),
            ).fetchone()
            if slot is None:
                raise SlotUnavailable(
                    "That time is not part of the doctor's schedule. "
                    "Check the available slots first."
                )
            try:
                cursor = conn.execute(
                    "INSERT INTO appointments (slot_id, patient_id, starts_at, status,"
                    " created_at, updated_at) VALUES (?, ?, ?, 'booked', ?, ?)",
                    (slot["id"], patient_id, stored, now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise self._integrity_error(exc) from exc
            return self._appointment(conn, int(cursor.lastrowid or 0))

    def cancel(self, doctor_id: str, patient_id: int, starts_at: datetime) -> Appointment:
        stored = to_storage(starts_at)
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                f"{_APPOINTMENT_SELECT} WHERE a.patient_id = ? AND d.id = ?"
                " AND a.starts_at = ? AND a.status = 'booked'",
                (patient_id, doctor_id, stored),
            ).fetchone()
            if row is None:
                raise AppointmentNotFound(
                    "I couldn't find an active appointment with those details."
                )
            cursor = conn.execute(
                "UPDATE appointments SET status = 'cancelled', updated_at = ?"
                " WHERE id = ? AND status = 'booked'",
                (to_storage(datetime.now(UTC)), row["id"]),
            )
            if cursor.rowcount != 1:
                raise AppointmentNotFound("That appointment is no longer active.")
            return self._appointment(conn, row["id"])

    def reschedule(
        self,
        doctor_id: str,
        patient_id: int,
        old_starts_at: datetime,
        new_starts_at: datetime,
    ) -> Appointment:
        old = to_storage(old_starts_at)
        new = to_storage(new_starts_at)
        if old == new:
            raise ValidationError("The new time is the same as the current appointment.")
        now = to_storage(datetime.now(UTC))
        with self.connect() as conn:
            # Serialize writers before reading: two concurrent reschedules must
            # not both observe the same active appointment.
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                f"{_APPOINTMENT_SELECT} WHERE a.patient_id = ? AND d.id = ?"
                " AND a.starts_at = ? AND a.status = 'booked'",
                (patient_id, doctor_id, old),
            ).fetchone()
            if row is None:
                raise AppointmentNotFound(
                    "I couldn't find an active appointment with those details."
                )
            slot = conn.execute(
                "SELECT id FROM slots WHERE doctor_id = ? AND starts_at = ?",
                (doctor_id, new),
            ).fetchone()
            if slot is None:
                raise SlotUnavailable("The new time is not part of the doctor's schedule.")
            # One transaction: if the insert fails, the cancellation is rolled
            # back and the patient keeps their original appointment.
            cancelled = conn.execute(
                "UPDATE appointments SET status = 'cancelled', updated_at = ?"
                " WHERE id = ? AND status = 'booked'",
                (now, row["id"]),
            )
            if cancelled.rowcount != 1:
                raise AppointmentNotFound("That appointment is no longer active.")
            try:
                cursor = conn.execute(
                    "INSERT INTO appointments (slot_id, patient_id, starts_at, status,"
                    " created_at, updated_at) VALUES (?, ?, ?, 'booked', ?, ?)",
                    (slot["id"], patient_id, new, now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise self._integrity_error(exc) from exc
            return self._appointment(conn, int(cursor.lastrowid or 0))

    def appointments_for_patient(
        self, patient_id: int, *, upcoming_after: datetime | None = None
    ) -> list[Appointment]:
        query = f"{_APPOINTMENT_SELECT} WHERE a.patient_id = ?"
        params: list[object] = [patient_id]
        if upcoming_after is not None:
            query += " AND a.status = 'booked' AND a.starts_at > ?"
            params.append(to_storage(upcoming_after))
        query += " ORDER BY a.starts_at"
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._appointment_from_row(row) for row in rows]

    # -------------------------------------------------------------- helpers

    def counts(self) -> dict[str, int]:
        with self.connect() as conn:
            return {
                table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])  # noqa: S608
                for table in ("doctors", "patients", "slots", "appointments", "studies")
            }

    def ping(self) -> bool:
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    @staticmethod
    def _integrity_error(exc: sqlite3.IntegrityError) -> Exception:
        message = str(exc).lower()
        if "patient_id" in message and "starts_at" in message:
            return SlotUnavailable("You already have another appointment at that time.")
        if "ux_appointments_active_slot" in message or "unique" in message:
            return SlotUnavailable("That slot was just taken. Please pick another time.")
        return ValidationError("That change conflicts with an existing appointment.")

    def _appointment(self, conn: sqlite3.Connection, appointment_id: int) -> Appointment:
        row = conn.execute(f"{_APPOINTMENT_SELECT} WHERE a.id = ?", (appointment_id,)).fetchone()
        if row is None:  # pragma: no cover - defensive
            raise AppointmentNotFound("The appointment could not be loaded.")
        return self._appointment_from_row(row)

    def _appointment_from_row(self, row: sqlite3.Row) -> Appointment:
        return Appointment(
            id=row["id"],
            doctor=self._doctor(row),
            patient_id=row["patient_id"],
            starts_at=from_storage(row["starts_at"]),
            status=AppointmentStatus(row["status"]),
        )

    @staticmethod
    def _doctor(row: sqlite3.Row) -> Doctor:
        keys = row.keys()
        return Doctor(
            id=row["doctor_id"] if "doctor_id" in keys else row["id"],
            name=row["doctor_name"] if "doctor_name" in keys else row["name"],
            specialization=Specialization(row["specialization"]),
            license_number=row["license_number"],
        )

    @staticmethod
    def _patient(row: sqlite3.Row) -> Patient:
        from datetime import date as date_cls

        return Patient(
            id=row["id"],
            name=row["name"],
            location=row["location"],
            age=row["age"],
            birth_date=date_cls.fromisoformat(row["birth_date"]),
            sex=row["sex"],
        )
