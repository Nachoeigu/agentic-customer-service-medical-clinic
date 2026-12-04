from __future__ import annotations

import pytest

from clinic_agent.config import Settings
from clinic_agent.errors import ValidationError
from clinic_agent.llm import build_chat_model


def test_openrouter_uses_the_vault_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "devigna-labs-vault")
    monkeypatch.setenv("OPENROUTER_API_KEY_BASE_URL", "http://gateway/openrouter")
    settings = Settings(_env_file=None, llm_model="openrouter:deepseek/deepseek-chat")

    model = build_chat_model(settings)

    assert model.model_name == "deepseek/deepseek-chat"
    assert str(model.openai_api_base) == "http://gateway/openrouter"


def test_openrouter_requires_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings = Settings(_env_file=None, llm_model="openrouter:deepseek/deepseek-chat")

    with pytest.raises(ValidationError, match="OPENROUTER_API_KEY"):
        build_chat_model(settings)


def test_explicit_base_url_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "devigna-labs-vault")
    monkeypatch.setenv("OPENROUTER_API_KEY_BASE_URL", "http://gateway/ignored")
    settings = Settings(
        _env_file=None,
        llm_model="openrouter:deepseek/deepseek-chat",
        llm_base_url="http://custom/v1",
    )

    model = build_chat_model(settings)

    assert str(model.openai_api_base) == "http://custom/v1"
