"""Loading the clinic catalog (services, practitioners, and their licenses)."""

from __future__ import annotations

import json
from pathlib import Path

from clinic_agent.errors import ValidationError
from clinic_agent.models import CatalogEntry, Doctor, Specialization


def load_catalog(data_dir: Path) -> list[CatalogEntry]:
    path = data_dir / "catalog.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValidationError(f"Clinic catalog not found at {path}.") from exc
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Clinic catalog at {path} is not valid JSON.") from exc

    entries: list[CatalogEntry] = []
    for item in raw:
        specialization = Specialization.parse(item["specialization"])
        if specialization is None:
            raise ValidationError(f"Unknown specialization in catalog: {item['specialization']!r}")
        doctors = [
            Doctor(
                id=Doctor.make_id(dentist["name"]),
                name=dentist["name"],
                specialization=specialization,
                license_number=dentist["license_number"],
            )
            for dentist in item["dentists"]
        ]
        entries.append(
            CatalogEntry(
                specialization=specialization,
                responsibilities=list(item.get("responsibilities", [])),
                doctors=doctors,
            )
        )
    return entries
