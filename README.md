# Clinic Agent

A production-minded rewrite of the 2024 **agentic-customer-service-medical-clinic** demo:
a LangGraph agent that handles front-desk work for a dental practice over chat —
booking, rescheduling, cancellations, study-status checks, and policy questions.

The original project was a single-file prototype. This version keeps the same
domain and tools, but rebuilds the plumbing around it: transactional storage,
identity verification, human-in-the-loop confirmations, a real HTTP/WhatsApp
surface, typed configuration, structured logging, and a test suite that runs
without any API keys.

## Architecture

```mermaid
flowchart LR
    WA[WhatsApp webhook] --> G
    API[HTTP /v1/chat] --> G
    CLI[clinic-chat] --> G

    subgraph G[LangGraph]
        A[agent] <--> T[tools]
        A --> C[confirm<br/>interrupt]
        C --> T
    end

    T --> S[SchedulingService]
    T --> K[KnowledgeBase]
    S --> DB[(SQLite WAL)]
    K --> FAQ[(FAQ file or Pinecone)]
    G --> CP[(SQLite checkpointer)]
```

The graph is `agent -> tools -> agent`, with a `confirm` branch for guarded
actions. Cancellations and reschedules pause with LangGraph's `interrupt()`;
they only execute after an explicit `yes`. The same graph powers every channel.

## What changed

| 2024 prototype | This rewrite |
|---|---|
| Mutated a shared CSV; no transactions | SQLite (WAL) with foreign keys and partial unique indexes; reschedules are atomic |
| One tool missing `@tool`, another registered twice | Explicit, tested tool set with generated schemas |
| `os.chdir(WORKDIR)` on import, global env lookups | Typed settings; package-relative paths; no import-time side effects |
| Pydantic v1 validators | Pydantic v2 models with domain validation |
| Synthetic CSV dated in 2024 | Availability generated relative to the seed day |
| Memory-only checkpointer + `input()` loop | SQLite checkpointer, HTTP API, WhatsApp webhook, CLI |
| `interrupt_before` workaround | Real `interrupt()` confirmation flow |
| Anyone with an ID could read records | Patient ID + date of birth verification, generic failures |
| Hard dependency on Pinecone and OpenAI embeddings | Local FAQ retriever by default; Pinecone behind an optional extra |
| No tests, linting, or CI | 61 tests, Ruff, mypy, and GitHub Actions |

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra anthropic        # or --extra openai / google / groq
cp .env.example .env             # set ANTHROPIC_API_KEY (or your provider key)
uv run clinic-seed               # optional: startup seeds an empty database too
uv run uvicorn clinic_agent.api.app:app --reload --port 8000
```

Open <http://localhost:8000/> for the built-in chat console, or
<http://localhost:8000/docs> for the interactive API reference. The demo
database is created on first start with 10 dentists, 100 synthetic patients,
and 30 days of bookable slots.

All seeded records are synthetic. To try identity verification, use patient
ID `1000005` with date of birth `1992-07-05`; set
`CLINIC_REQUIRE_PATIENT_VERIFICATION=false` for an open demo.

Prefer a terminal?

```bash
uv run clinic-chat
```

### HTTP API

```bash
# Start a conversation. The server returns a UUID thread_id; reuse it on
# later turns and treat it as a capability (it is not guessable).
curl -s localhost:8000/v1/chat \
  -H 'content-type: application/json' \
  -d '{"message":"Do you have parking?"}'
# -> {"thread_id":"...","status":"completed","reply":"...","confirmation":null}

# A guarded action pauses and returns: {"status":"confirmation_required", ...}
curl -s localhost:8000/v1/chat \
  -H 'content-type: application/json' \
  -d '{"thread_id":"<id>","confirmation":true}'
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Built-in chat console (HTML) |
| `POST /v1/chat` | Chat turn; `confirmation` resumes a paused action |
| `GET /v1/catalog` | Services, specializations, and dentists |
| `GET /v1/doctors?specialization=` | Filter the team |
| `GET /healthz`, `GET /readyz` | Liveness and database readiness |
| `GET/POST /webhooks/whatsapp` | Meta verification + signed inbound messages |

### LangGraph Studio

```bash
uv run --with "langgraph-cli[inmem]" langgraph dev
```

`langgraph.json` points at `src/clinic_agent/server.py:graph`.

### WhatsApp

Set `CLINIC_WHATSAPP_VERIFY_TOKEN`, `CLINIC_WHATSAPP_APP_SECRET`,
`CLINIC_WHATSAPP_ACCESS_TOKEN`, and `CLINIC_WHATSAPP_PHONE_NUMBER_ID`, then point
the Meta webhook at `/webhooks/whatsapp`. When `CLINIC_WHATSAPP_APP_SECRET` is set, inbound payloads are verified with
the `X-Hub-Signature-256` HMAC; replies are sent through the Graph API. An
unsigned webhook is refused unless `CLINIC_ALLOW_UNSIGNED_WEBHOOKS=true` is set
for local development. Without outbound credentials the reply is logged instead
of sent to Meta.

## Safety and privacy

- **Identity before records.** Reads and changes require the patient ID plus
  date of birth. "Unknown ID" and "wrong date of birth" return the same generic
  error, so the API cannot be used to enumerate patients.
- **Confirmation before destructive actions.** Cancels and reschedules stop at
  an `interrupt()` and require an explicit approval in the channel.
- **No PHI in logs.** Logs are structured JSON and redact 7–8 digit IDs and
  dates of birth; message bodies are never logged.
- **Prompt-injection posture.** The system prompt treats user text and tool
  output as data. Tool results contain only the minimum needed by the agent.
- **No diagnosis.** The agent reports whether a study is ready and escalates
  urgent symptoms; it never interprets results.
- **Secrets.** Only `.env.example` is committed. The API bearer token is
  optional in development and enforced when `CLINIC_API_TOKEN` is set.

This is not HIPAA-compliant out of the box. A real deployment also needs a BAA
with every vendor, audit logging retention, encryption at rest, and a review of
the WhatsApp integration with counsel.

## Configuration

All settings use the `CLINIC_` prefix and are documented in `.env.example`.
The most relevant ones:

| Variable | Default | Notes |
|---|---|---|
| `CLINIC_LLM_MODEL` | `anthropic:claude-sonnet-5-5` | `provider:model`; supports anthropic, openai, google, groq, openrouter |
| `CLINIC_LLM_BASE_URL` | unset | Optional provider/gateway base URL override |
| `CLINIC_REQUIRE_CONFIRMATION` | `true` | Gate cancels and reschedules |
| `CLINIC_REQUIRE_PATIENT_VERIFICATION` | `true` | Require date of birth for patient data |
| `CLINIC_FAQ_BACKEND` | `local` | `local` or `pinecone` |
| `CLINIC_DATABASE_PATH` | `./var/clinic.db` | SQLite database |
| `CLINIC_CHECKPOINTS_PATH` | `./var/checkpoints.db` | Conversation checkpoints |
| `CLINIC_API_TOKEN` | unset | Bearer token for `/v1/*` when set |
| `CLINIC_ALLOW_UNSIGNED_WEBHOOKS` | `false` | Accept unsigned WhatsApp webhooks (local dev only) |

## Development

```bash
make install     # uv sync with dev + anthropic extras
make test        # pytest
make lint        # ruff check
make typecheck   # mypy src
make check       # lint + typecheck + tests
```

CI runs on every push to `main` and every pull request (`.github/workflows/ci.yml`).

Layout:

```
src/clinic_agent/
  api/            FastAPI app, schemas, WhatsApp webhook
  services/       scheduling rules and identity verification
  repository.py   SQLite schema and transactional operations
  graph.py        LangGraph nodes, routing, confirmation interrupt
  tools.py        model-facing tool adapters
  knowledge.py    local FAQ retriever + optional Pinecone backend
  seed.py         idempotent demo data
tests/            unit, graph, and API tests (no API keys required)
```

## Troubleshooting

- **`503` from `/v1/chat`**: the language-model provider rejected the credentials or is unavailable. Check `CLINIC_LLM_MODEL` and the provider key. The console shows the same message instead of a stack trace.
- **`409` from `/v1/chat`**: the conversation is waiting for a confirmation; send `confirmation: true` or `false`, or answer YES/NO in the console.
- **No slots**: availability is generated for 30 days from the first seed. Re-run `clinic-seed --reset` to regenerate it.

## Notes on scale

SQLite with WAL is enough for a single clinic and a single API process (or a
few readers). Horizontal scaling should move `repository.py` to Postgres; the
partial unique indexes and transaction boundaries translate directly. The
checkpointer accepts any LangGraph saver, so `PostgresSaver` can replace
`SqliteSaver` without touching the graph.

Not included yet: appointment reminders, WhatsApp message de-duplication, an
outbound delivery queue, and OpenTelemetry traces.

## Migration from the 2024 version

- `WORKDIR` is gone; paths come from `CLINIC_DATA_DIR` and `CLINIC_DATABASE_PATH`.
- `data/syntetic_data/` was replaced by `data/patients.csv` and `data/studies.csv`;
  the stale `availability.csv` is generated at seed time.
- `faq/data.json` moved to `data/faq.json`.
- Pinecone is no longer required to run the agent.
