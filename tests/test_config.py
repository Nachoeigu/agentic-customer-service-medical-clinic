from __future__ import annotations

from clinic_agent.config import Settings


def test_blank_optional_values_become_none(monkeypatch) -> None:
    monkeypatch.setenv("CLINIC_API_TOKEN", "")
    monkeypatch.setenv("CLINIC_WHATSAPP_VERIFY_TOKEN", "")
    monkeypatch.setenv("CLINIC_WHATSAPP_PHONE_NUMBER_ID", "")
    settings = Settings(_env_file=None)
    assert settings.api_token is None
    assert settings.whatsapp_verify_token is None
    assert settings.whatsapp_phone_number_id is None


def test_model_setting_requires_provider_prefix() -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_model="claude-sonnet")
