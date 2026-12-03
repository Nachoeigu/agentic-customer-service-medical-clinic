.PHONY: install seed api test lint format typecheck check

install:
	uv sync --extra dev --extra anthropic

seed:
	uv run clinic-seed --reset

api:
	uv run uvicorn clinic_agent.api.app:app --host 0.0.0.0 --port 8000 --reload

test:
	uv run pytest --cov=src/clinic_agent --cov-report=term-missing

lint:
	uv run ruff check .

format:
	uv run ruff format .

typecheck:
	uv run mypy src

check: lint typecheck test
