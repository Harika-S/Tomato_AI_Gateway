# Tomato AI Gateway

An internal, production-ready AI Gateway that connects multiple LLM providers (OpenAI, Anthropic) behind a single **OpenAI-compatible API**, with intelligent routing, automatic fallback, team-based API keys, budgets, rate limits, semantic caching, PII guardrails, prompt version management, evaluations, asynchronous tracing, an observability dashboard, and a reference **Tomato refund-resolution agent**.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design and [docs/ai_usage_log.md](docs/ai_usage_log.md) for the AI usage log.

## Features

| Milestone | Feature set |
| --- | --- |
| M1 – Gateway | OpenAI-compatible `POST /v1/chat/completions`, SSE streaming, tool/function calling, per-team API keys |
| M2 – Routing & resilience | cheapest / fastest / best / auto routing, fallback on 429 / 5xx / timeout, exponential-backoff retries, circuit breaker (closed / open / half-open), provider health tracking, `X-Tomato-Chaos: fail-provider=<name>` chaos header |
| M3 – Budgets & limits | token and rupee budgets per team, requests-per-minute (Redis), 429 responses, usage accounting that matches provider-reported token counts |
| M4 – Semantic cache | pgvector embedding cache, configurable similarity threshold and TTL, team isolation, model + prompt-version awareness, hit/miss metrics |
| M5 – Guardrails | phone / email / Aadhaar / PAN redaction before requests leave the gateway or enter logs, blocked-topic policies, JSON-schema output validation with one automatic repair retry |
| M6 – Prompts & evals | versioned prompts with variables, prompt registry, promote a version without redeploying, evaluation datasets, background eval jobs, prompt V1 vs V2 and model-vs-model comparison (accuracy / latency / cost) |
| M7 – Observability | asynchronous tracing (Gateway → queue → trace store, never blocks a request), Streamlit dashboard with P50/P95 latency, error rate, total requests, provider usage, spend by team, cache hit rate, fallback frequency |
| M8 – Refund agent | Tomato refund-resolution agent with tools over a mock orders DB, communicates with LLMs **only** through the gateway, shows request traces |

## Project structure

```
tomato-ai-gateway/
├── app/
│   ├── main.py               # FastAPI entrypoint, /health, lifespan
│   ├── config.py             # env-driven settings + model catalog
│   ├── database.py           # async SQLAlchemy engine/session
│   ├── models.py             # teams, keys, usage, prompts, evals, traces, cache
│   ├── schemas.py            # OpenAI-compatible Pydantic schemas
│   ├── gateway/              # M1/M3: chat completions endpoint, rate limits
│   ├── control_plane/        # team onboarding + provider list APIs
│   ├── routing/              # M2: router, fallback, chaos header parsing
│   ├── providers/            # OpenAI + Anthropic providers (real HTTP calls)
│   ├── cache/                # M4: pgvector semantic cache
│   ├── guardrails/           # M5: PII redaction, blocked topics, JSON repair
│   ├── prompts/              # M6: versioned prompt registry
│   ├── evaluations/          # M6: background evaluation runner
│   ├── tracing/              # M7: async trace queue → trace store
│   └── agent/                # M8: refund agent + mock orders DB tools
├── frontend/
│   ├── dashboard.py          # Streamlit observability dashboard
│   └── agent_app.py           # Streamlit refund-agent chat UI
├── tests/                    # pytest suite (see Tests)
├── db/init.sql               # pgvector + pgcrypto extensions
├── docs/ai_usage_log.md
├── docker-compose.yml
├── Dockerfile.py              # Dockerfile content (see note below)
├── .dockerignore               # keeps secrets/dev files out of the image
├── .github/workflows/ci.yml    # GitHub Actions CI (pytest on every push/PR)
├── requirements.txt
├── .env.example
└── .gitignore
```

> **Dockerfile note:** the workspace file tool forces an extension on extension-less files, so the Dockerfile is saved as `Dockerfile.py`. `docker-compose.yml` already points at it via `dockerfile: Dockerfile.py` (Docker accepts any filename). Optionally rename it to `Dockerfile` locally and drop the `dockerfile:` key. The image runs as an unprivileged user (`tomato`), includes a `HEALTHCHECK` on `/health`, and `.dockerignore` keeps `.env`, `.git` and dev-only files out of the build context.

## Prerequisites

* Python 3.11+
* Docker + Docker Compose
* An OpenAI API key and an Anthropic API key

## Setup

```bash
git clone <your-repo-url> tomato-ai-gateway
cd tomato-ai-gateway
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and fill in OPENAI_API_KEY and ANTHROPIC_API_KEY.
```

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | postgres on localhost:5432 | Postgres (asyncpg) with pgvector |
| `DASHBOARD_DATABASE_URL` | same, psycopg2 | Sync DSN for the Streamlit dashboard |
| `REDIS_URL` | redis://localhost:6379/0 | Rate limits + budget counters (empty → in-memory fallback) |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | – | Provider credentials (never hardcode) |
| `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` | official APIs | Provider base URLs |
| `EMBEDDING_MODEL` | text-embedding-3-small | Embeddings for the semantic cache |
| `ADMIN_KEY` | unsafe built-in default | Admin key for control-plane endpoints — set a strong random value; the gateway logs a startup warning on well-known defaults |
| `GATEWAY_PUBLIC_URL` / `GATEWAY_HOST` / `GATEWAY_PORT` | localhost:8000 | Gateway address |
| `AGENT_API_KEY` | empty | Optional pre-provisioned key for the refund agent (else it self-onboards) |
| `PROVIDER_TIMEOUT_SECONDS`, `MAX_RETRIES`, `RETRY_BACKOFF_BASE_SECONDS` | 60 / 3 / 0.5 | Resilience tuning |
| `CIRCUIT_FAILURE_THRESHOLD`, `CIRCUIT_RESET_SECONDS` | 3 / 30 | Circuit breaker tuning |
| `DEFAULT_RPM`, `DEFAULT_BUDGET_INR`, `DEFAULT_TOKEN_BUDGET`, `USD_TO_INR` | 60 / 500 / 1M / 85 | Defaults for new teams |
| `CACHE_ENABLED`, `CACHE_SIMILARITY_THRESHOLD`, `CACHE_TTL_SECONDS` | true / 0.92 / 3600 | Semantic cache |
| `TRACING_QUEUE_SIZE` | 5000 | Async trace queue capacity |

## Running

### Everything with Docker Compose

```bash
cp .env.example .env   # fill in provider keys first
docker compose up --build
```

Starts:

* **postgres** (pgvector/pgvector:pg16) on `:5432` — initializes `vector` + `pgcrypto` from `db/init.sql`; app tables are created by SQLAlchemy on startup
* **redis** on `:6379`
* **gateway** on `http://localhost:8000` (health: `GET /health`)
* **dashboard** (Streamlit) on `http://localhost:8501`

Run the refund-agent chat UI separately (it reuses the same venv):

```bash
streamlit run frontend/agent_app.py
```

### Local development

```bash
docker compose up -d postgres redis   # infra only
uvicorn app.main:app --reload --port 8000
streamlit run frontend/dashboard.py
```

## API examples

### Onboard a team (get an API key)

```bash
curl -s -X POST http://localhost:8000/api/eval/team \
  -H "Content-Type: application/json" \
  -d '{"rpm": 60, "budget_inr": 500, "blocked_topics": []}'
# → {"api_key": "tomato-..."}
```

### List providers

```bash
curl -s http://localhost:8000/api/eval/providers
# → {"providers": ["openai", "anthropic"]}
```

### Chat completion (OpenAI-compatible)

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer tomato-<your-team-key>" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}'
```

`model: "auto"` routes by the team's routing strategy. Auth also accepts `X-Api-Key: <key>`.

### Streaming (SSE)

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer tomato-<key>" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "stream": true, "messages": [{"role": "user", "content": "Hi"}]}'
```

### Tool calling

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer tomato-<key>" -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Where is order 1001?"}],
       "tools": [{"type": "function", "function": {"name": "lookup_order",
       "description": "Look up an order by ID",
       "parameters": {"type": "object", "properties": {"order_id": {"type": "integer"}},
       "required": ["order_id"]}}}]}'
```

### Versioned prompt (registry)

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer tomato-<key>" -H "Content-Type: application/json" \
  -d '{"model": "auto",
       "messages": [{"role": "user", "content": "Refund order 1001 please"}],
       "prompt": {"name": "refund_policy", "version": 2, "variables": {"policy_days": 30}}}'
```

### Chaos header (force a provider to fail)

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer tomato-<key>" \
  -H "X-Tomato-Chaos: fail-provider=openai" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}'
# OpenAI is treated as failed; the gateway falls back to Anthropic.
```

### Errors

* `401` – missing/invalid API key
* `429` – rate limit exceeded or rupee/token budget exceeded
* `400` – blocked topic or invalid request
* `422` – model output failed JSON-schema validation after the repair retry
* `502` – all providers failed (after retries and fallback)

## Tests

```bash
pytest tests/ -v
```

The suite is **99 tests, all passing** (`python -m pytest -q`), and it runs automatically on every push and pull request via GitHub Actions (`.github/workflows/ci.yml`). It covers: API authentication, streaming, tool calling, provider routing, provider fallback, circuit breaker (including single-probe half-open and queue-failure handling), chaos header, budget enforcement, rate limits, cache isolation, PII redaction, JSON validation + repair, prompt versioning, evaluation, asynchronous tracing (including trace-worker crash resilience), and the refund agent. Tests use SQLite (aiosqlite), fakeredis, and respx-mocked provider HTTP — no real provider keys are needed.

## Test logins

There are no user logins; access is via per-team API keys obtained from `POST /api/eval/team`. For local Docker the Postgres login is `tomato` / `tomato` (compose-only default; change it for any real deployment). The refund agent self-onboards and gets its own key automatically (or set `AGENT_API_KEY`).

## Deployment (public URL)

1. Provision a VM (or any Docker host) and point a DNS record at it.
2. Copy the repo and a filled-in `.env` to the server; never commit `.env`.
3. `docker compose up --build -d`.
4. Put a reverse proxy with TLS in front (nginx / Caddy / a cloud load balancer) for `https://your-domain` → `:8000` (gateway) and `:8501` (dashboard). Caddy example:

```
your-domain.com {
  reverse_proxy localhost:8000
}
dashboard.your-domain.com {
  reverse_proxy localhost:8501
}
```

5. `GET /health` is the health check for load balancers and uptime monitors.

For managed hosting, deploy the same compose stack to Render / Fly.io / Railway / ECS; keep Postgres (pgvector) and Redis managed or containerized as above.

## Security notes

* All credentials come from environment variables; nothing is hardcoded.
* The gateway logs a startup warning if `ADMIN_KEY` is empty or a well-known default.
* The Docker image runs as an unprivileged user, and `.dockerignore` keeps `.env` out of the build context.
* API keys are stored only as SHA-256 hashes with a display prefix.
* PII (phone, email, Aadhaar, PAN) is redacted before requests leave the gateway and before anything is stored.
* The semantic cache is team-isolated and aware of model + prompt version.
