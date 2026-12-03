from __future__ import annotations

from pathlib import Path

import pytest

from clinic_agent.config import Settings
from clinic_agent.knowledge import LocalFAQKnowledgeBase, load_faq
from clinic_agent.repository import ClinicRepository
from clinic_agent.seed import seed_database
from clinic_agent.services.scheduling import SchedulingService
from tests.support import DATA_DIR


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=DATA_DIR,
        database_path=tmp_path / "clinic.db",
        checkpoints_path=tmp_path / "checkpoints.db",
        require_patient_verification=False,
        require_confirmation=True,
        llm_model="anthropic:test-model",
    )


@pytest.fixture
def repository(settings: Settings) -> ClinicRepository:
    settings.ensure_runtime_dirs()
    repo = ClinicRepository(settings.database_path)
    repo.initialize()
    seed_database(repo, settings)
    return repo


@pytest.fixture
def service(repository: ClinicRepository, settings: Settings) -> SchedulingService:
    return SchedulingService(repository, settings)


@pytest.fixture
def knowledge() -> LocalFAQKnowledgeBase:
    return LocalFAQKnowledgeBase(load_faq(DATA_DIR))
