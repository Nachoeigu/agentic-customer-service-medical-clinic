from __future__ import annotations

from clinic_agent.observability import redact


def test_redact_hides_ids_and_dob() -> None:
    masked = redact("patient 1000005 born 1992-07-05")
    assert "1000005" not in masked
    assert "1992-07-05" not in masked
    assert "[patient-id]" in masked
    assert "[dob]" in masked


def test_redact_keeps_short_numbers() -> None:
    assert redact("appointment 42 at 09:00") == "appointment 42 at 09:00"
