"""Domain models shared by the storage, service, and agent layers."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

PatientId = Annotated[int, Field(ge=1_000_000, le=99_999_999)]


class Specialization(StrEnum):
    GENERAL_DENTIST = "general_dentist"
    COSMETIC_DENTIST = "cosmetic_dentist"
    PROSTHODONTIST = "prosthodontist"
    PEDIATRIC_DENTIST = "pediatric_dentist"
    EMERGENCY_DENTIST = "emergency_dentist"
    ORAL_SURGEON = "oral_surgeon"
    ORTHODONTIST = "orthodontist"

    @property
    def label(self) -> str:
        return self.value.replace("_", " ").title()

    @classmethod
    def parse(cls, value: str) -> Specialization | None:
        """Accept slugs, display labels, and the legacy catalog names."""
        key = " ".join(value.strip().lower().replace("_", " ").split())
        key = key.replace("(pedodontist)", "").replace("pedodontist", "pediatric dentist").strip()
        aliases = {member.value.replace("_", " "): member for member in cls}
        return aliases.get(key)


class Doctor(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    specialization: Specialization
    license_number: str

    @staticmethod
    def make_id(name: str) -> str:
        return "-".join(name.strip().lower().replace(".", "").split())


class Patient(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: PatientId
    name: str
    location: str | None = None
    age: int | None = None
    birth_date: date
    sex: str | None = None


class AppointmentStatus(StrEnum):
    BOOKED = "booked"
    CANCELLED = "cancelled"


class Appointment(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    doctor: Doctor
    patient_id: PatientId
    starts_at: datetime
    status: AppointmentStatus


class StudyResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    patient_id: PatientId
    study: str
    ready: bool


class CatalogEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    specialization: Specialization
    responsibilities: list[str]
    doctors: list[Doctor]


class FAQEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: Annotated[str, StringConstraints(min_length=3, max_length=500)]
    answer: Annotated[str, StringConstraints(min_length=1, max_length=4_000)]

    @field_validator("question", "answer")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()
