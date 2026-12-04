"""Chat-model factory.

Provider SDKs are optional extras: importing the app never requires every
vendor package to be installed.
"""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

from clinic_agent.config import Settings
from clinic_agent.errors import ValidationError


def build_chat_model(settings: Settings) -> BaseChatModel:
    provider = settings.llm_provider
    common: dict[str, object] = {
        "model": settings.llm_name,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": settings.llm_max_retries,
    }
    # Some models only accept their built-in temperature; omit the parameter
    # unless the deployment explicitly configures one.
    if settings.llm_temperature is not None:
        common["temperature"] = settings.llm_temperature
    # Vault-provided credentials expose a per-provider gateway URL.
    base_url = settings.llm_base_url or os.getenv(f"{provider.upper()}_API_KEY_BASE_URL")
    if base_url:
        common["base_url"] = base_url

    try:
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(**common)
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(**common)
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(**common)
        if provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(**common)
        if provider == "openrouter":
            from langchain_openai import ChatOpenAI

            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise ValidationError(
                    "OPENROUTER_API_KEY is not set. Load it in the vault or the environment."
                )
            if "base_url" not in common:
                common["base_url"] = "https://openrouter.ai/api/v1"
            return ChatOpenAI(**common, api_key=api_key)
    except ImportError as exc:
        raise ValidationError(
            f"The '{provider}' provider is not installed. "
            f"Install it with: pip install 'clinic-agent[{provider}]'"
        ) from exc

    raise ValidationError(
        f"Unsupported provider '{provider}'. Use anthropic, openai, google, groq, or openrouter."
    )
