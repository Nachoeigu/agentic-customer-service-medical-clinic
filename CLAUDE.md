# Clinic Agent

LangGraph customer-service agent for a dental clinic. Handles availability,
booking, cancellation/reschedule (with human confirmation), study status, and
FAQ questions. Python 3.11+, src layout, package `clinic_agent`.

## Commands

- `uv sync --extra dev --extra anthropic` — install (other providers: openai/google/groq)
- `uv run pytest` — tests; no API keys needed (uses `tests/fakes.py`)
- `uv run ruff check .` / `uv run ruff format .`
- `uv run mypy src`
- `uv run clinic-seed [--reset]` — create/seed `var/clinic.db`
- `uv run uvicorn clinic_agent.api.app:app --port 8000`

## Architecture

- `api/` FastAPI + WhatsApp webhook. `/v1/chat` returns either a reply or a
  `confirmation_required` payload; resume with `confirmation: true|false`.
- `graph.py` agent ⇄ tools, plus `confirm` node using `interrupt()`.
- `services/scheduling.py` business rules: DOB verification, no past slots.
- `repository.py` SQLite/WAL, transactions, partial unique indexes.
- `tools.py` model-facing adapters; guarded tools read `InjectedState.approval_granted`.
- `knowledge.py` local FAQ retrieval by default; Pinecone optional.

## Conventions

- Never log message bodies, patient IDs, or dates of birth (`observability.redact`).
- Errors shown to patients come from `errors.ClinicError`; keep them PHI-safe.
- Dates cross layers as `date`/`datetime`; storage is ISO-8601 UTC (`timeutil`).
- Add a test at the layer you change; graph behavior is tested with a scripted model.
- Do not commit `.env`, `var/`, or generated databases.
