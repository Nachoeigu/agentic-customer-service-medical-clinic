from __future__ import annotations

from clinic_agent.config import Settings


def test_blank_optional_values_become_none(monkeypatch) -> None:
    monkeypatch.setenv("CLINIC_API_TOKEN", "")
    monkeypatch.setenv("CLINIC_WHATSAPP_VERIFY_TOKEN", "")
    monkeypatch.setenv("CLINIC_WHATSAPP_PHONE_NUMBER_ID", "")
    monkeypatch.setenv("CLINIC_LLM_TEMPERATURE", "")
    settings = Settings(_env_file=None)
    assert settings.api_token is None
    assert settings.whatsapp_verify_token is None
    assert settings.whatsapp_phone_number_id is None
    assert settings.llm_temperature is None


def test_model_setting_requires_provider_prefix() -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_model="claude-sonnet")


def test_explicit_temperature_is_kept() -> None:
    assert Settings(_env_file=None, llm_temperature=0.2).llm_temperature == 0.2
