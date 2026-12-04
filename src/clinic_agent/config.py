"""Application settings.

Every value can be overridden with a ``CLINIC_``-prefixed environment variable.
The package never changes the process working directory and never reads global
state at import time beyond building the settings object itself.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CLINIC_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    clinic_name: str = "Ovide Dental Clinic"
    timezone: str = "America/Los_Angeles"

    data_dir: Path = PROJECT_ROOT / "data"
    database_path: Path = PROJECT_ROOT / "var" / "clinic.db"
    checkpoints_path: Path = PROJECT_ROOT / "var" / "checkpoints.db"

    llm_model: str = "anthropic:claude-sonnet-5-5"
    llm_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    llm_base_url: str | None = None
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    require_confirmation: bool = True
    require_patient_verification: bool = True

    faq_backend: str = "local"
    pinecone_index_name: str = "clinic-faq"
    pinecone_api_key: SecretStr | None = None

    api_token: SecretStr | None = None
    cors_origins: list[str] = []

    whatsapp_verify_token: SecretStr | None = None
    whatsapp_app_secret: SecretStr | None = None
    whatsapp_access_token: SecretStr | None = None
    whatsapp_phone_number_id: str | None = None
    allow_unsigned_webhooks: bool = False

    log_level: str = "INFO"
    log_json: bool = True

    @field_validator(
        "api_token",
        "pinecone_api_key",
        "whatsapp_verify_token",
        "whatsapp_app_secret",
        "whatsapp_access_token",
        "whatsapp_phone_number_id",
        "llm_temperature",
        "llm_base_url",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("faq_backend")
    @classmethod
    def _validate_backend(cls, value: str) -> str:
        normalized = value.lower()
        if normalized not in {"local", "pinecone"}:
            raise ValueError("faq_backend must be 'local' or 'pinecone'")
        return normalized

    @field_validator("llm_model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        provider, _, name = value.partition(":")
        if not provider or not name:
            raise ValueError("llm_model must look like 'provider:model-name'")
        return value

    @property
    def llm_provider(self) -> str:
        return self.llm_model.partition(":")[0]

    @property
    def llm_name(self) -> str:
        return self.llm_model.partition(":")[2]

    def ensure_runtime_dirs(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoints_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
