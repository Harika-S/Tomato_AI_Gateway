# Tomato AI Gateway — Architecture

## Architecture diagram

```
                        ┌────────────────────────────┐        ┌──────────────┐
  Client / Agent ──────▶│  FastAPI Gateway (:8000)   │◀──────▶│  Redis       │
  (OpenAI SDK, curl,    │                            │        │  RPM + budget│
   Streamlit agent UI)  │  auth → limits → guardrails │        │  counters    │
                        │  → prompt → cache → route  │        └──────────────┘
                        └───────┬───────────┬────────┘
                                │           │ async queue
              ┌─────────────────▼───┐   ┌───▼────────────────────┐
              │  Providers layer    │   │  Trace writer (asyncio) │
              │  OpenAI │ Anthropic │   │  queue → trace store    │
              └─────────┬───────────┘   └───┬────────────────────┘
                        │                   │
                        ▼                   ▼
                 ┌──────────────────────────────────┐
                 │  PostgreSQL + pgvector           │
                 │  teams, keys, usage, prompts,    │
                 │  evals, traces, cache_embeddings │
                 └──────────────────────────────────┘
                        ▲
   Streamlit dashboard  │  reads usage + traces (P50/P95, error rate,
   (:8501) ─────────────┘  provider usage, spend, cache hit rate, fallbacks)

   Refund agent (frontend/agent_app.py + app/agent) — talks to LLMs
   ONLY via the gateway's /v1/chat/completions, using tools over a mock
   orders database.
```

## Request flow

A `POST /v1/chat/completions` request passes through these stages, in order:

1. **Auth** — `Authorization: Bearer <team-key>` (or `X-Api-Key`). The key is SHA-256-hashed and looked up in `api_keys`; the row maps to the team and its policies. Missing/unknown key → `401`.
2. **Rate limit** — Redis sliding-window counter per team; over RPM → `429`.
3. **Budget check** — token and rupee budgets from the `teams` row; exceeded → `429`.
4. **Guardrails (input)** — blocked-topic policy check (refuse → `400` before any provider work), then PII redaction (phone, email, Aadhaar, PAN) so nothing sensitive leaves the gateway or is stored.
5. **Prompt registry** — optional `prompt: {name, version, variables}` resolves a versioned template, renders variables, and prepends it as the system message. The cache and traces are tagged with the prompt version.
6. **Semantic cache** — the request is embedded; a pgvector similarity search (cosine) scoped to `team_id + model + prompt_version` and within the TTL can return a cached response without any provider call. Hit/miss is recorded in metrics and the trace.
7. **Routing** — `model: "auto"` or an unknown model routes by the team's strategy (cheapest / fastest / best) over the model catalog; chaos-header-named providers are treated as failed. The router produces an ordered candidate list.
8. **Provider execution with resilience** — for each candidate: circuit breaker check → call with per-try timeout; on 429 / 5xx / timeout, exponential-backoff retry, then fallback to the next candidate. Provider health (rolling latency) feeds the `fastest` strategy.
9. **Guardrails (output)** — optional `response_format` JSON schema validation; one automatic repair retry that re-asks the provider with the validation error.
10. **Usage accounting** — the provider-reported `prompt_tokens` / `completion_tokens` are persisted as `usage_records` with INR cost from the model catalog, and budget counters are incremented by exactly those counts.
11. **Async tracing** — the outcome (request ID, team, route, provider, model, tokens, cost, latency, cache hit, fallback, error) is put on an asyncio queue; a background writer persists it to `traces`. The user request never blocks on this.
12. **Response** — OpenAI-compatible JSON, or SSE `chat.completion.chunk` stream when `stream: true`.

## Database model (PostgreSQL + pgvector)

| Table | Purpose / key columns |
| --- | --- |
| `teams` | name (unique), routing_strategy (cheapest/fastest/best), rpm, budget_inr, token_budget, blocked_topics (JSON) |
| `api_keys` | team_id → teams, key_hash (SHA-256, unique, indexed), key_prefix, active |
| `usage_records` | request_id, team_id, provider, model, input_tokens, output_tokens, cost_inr, created_at — matches provider token counts |
| `traces` | request_id, team_id/name, route, provider, model, tokens, cost_inr, latency_ms, cache_hit, fallback_used, error, status_code |
| `prompts` | name (unique), active_version_id → prompt_versions |
| `prompt_versions` | prompt_id, version (unique per prompt), template, is_active |
| `eval_datasets` / `eval_items` | dataset name; per-item input, expected_output, variables (JSON) |
| `eval_jobs` / `eval_results` | job status (pending/running/done/failed), compare_type (prompt_versions/models), config JSON; per-item output, correct, latency_ms, cost_inr |
| `cache_entries` | team_id (indexed), model, prompt_version, embedding (vector 1536), response (JSON), created_at (TTL) |

`db/init.sql` only enables the `vector` and `pgcrypto` extensions; application tables are created by SQLAlchemy (`app.database.init_db`) at gateway startup, so schema changes ship with the code.

## Service responsibilities

| Module | Responsibility |
| --- | --- |
| `app/main.py` | FastAPI app, CORS, lifespan (DB init, trace-writer start/stop), `/health` |
| `app/config.py` | Env-driven settings, model catalog (price/quality/latency), INR cost estimation |
| `app/gateway/api.py` | `POST /v1/chat/completions`: pipeline above, streaming + tools |
| `app/gateway/limits.py` | RPM, token/rupee budget enforcement, usage accounting (Redis-backed, in-memory fallback) |
| `app/control_plane/api.py` | `POST /api/eval/team` (onboarding, returns API key), `GET /api/eval/providers`, prompt registry + eval admin endpoints |
| `app/routing/router.py` | Strategy scoring, candidate ordering, fallback, chaos header parsing (`fail-provider=<name>`), `AllProvidersFailedError` |
| `app/providers/*` | OpenAI and Anthropic adapters (real httpx calls, SSE, tools, usage), OpenAI↔Anthropic translation |
| `app/cache/semantic_cache.py` | Embedding, pgvector similarity search, TTL, team/model/prompt-version scoping, hit/miss metrics |
| `app/guardrails/guardrails.py` | Regex redaction (phone/email/Aadhaar/PAN), blocked topics, JSON-schema validation + one repair retry |
| `app/prompts/registry.py` | Versioned prompt CRUD, variable rendering, activation/promotion without redeploy |
| `app/evaluations/runner.py` | Background eval jobs: dataset execution, V1-vs-V2 and model-vs-model compare, accuracy/latency/cost |
| `app/tracing/tracer.py` | Asyncio queue + background writer to `traces`; bounded queue, never blocks requests |
| `app/agent/*` | Refund agent loop (tool calls via gateway only) + mock orders/customers/refunds DB with 30-day policy tools |
| `frontend/dashboard.py` | Observability: P50/P95, error rate, total requests, provider usage, spend by team, cache hit rate, fallback frequency, recent traces |
| `frontend/agent_app.py` | Refund-agent chat UI: answers, tool calls, request traces |

## Routing design

The model catalog in `app/config.py` carries, per model: provider, USD prices per 1M input/output tokens, a quality score, and a rolling average latency updated from real responses.

* `cheapest` — lowest estimated cost (input + output pricing)
* `fastest` — lowest rolling average latency
* `best` — highest quality score
* `auto` — uses the team's configured strategy; an explicit known model name is honored as-is

Candidates are ordered by score and filtered by the circuit breaker and the chaos header. If every candidate fails, the gateway returns `502` (`AllProvidersFailedError`) rather than silently degrading.

## Circuit breaker design

Per-provider, in-process state machine:

* **closed** — calls pass through; consecutive failures are counted.
* **open** — after `CIRCUIT_FAILURE_THRESHOLD` (default 3) consecutive failures, calls are rejected immediately and the gateway falls back to another provider.
* **half-open** — after `CIRCUIT_RESET_SECONDS` (default 30 s) exactly one probe call is allowed at a time; concurrent calls are rejected while the probe is in flight. Success closes the breaker, failure re-opens it.

Retries use exponential backoff (`RETRY_BACKOFF_BASE_SECONDS`, default 0.5) on 429 / 5xx / timeout before the breaker records a failure and fallback proceeds. The `X-Tomato-Chaos: fail-provider=<name>` header marks a provider as failed for that request only — used to test fallback without waiting for a real outage.

## Cache isolation

`cache_entries` rows are keyed by `team_id + model + prompt_version`, and the similarity search filters on exactly those columns (plus TTL on `created_at`) before the threshold check. A query from team A can therefore never retrieve team B's cached response, and answers for a different model or a different prompt version never leak across versions. Similarity threshold and TTL are configurable (`CACHE_SIMILARITY_THRESHOLD`, `CACHE_TTL_SECONDS`); the embedding model is `EMBEDDING_MODEL`. Hits and misses are exported as metrics and appear on the dashboard's cache hit rate.

## Security

* **Secrets** — every credential comes from environment variables (`.env.example` documents them); nothing is hardcoded, and `.env` is git-ignored. The gateway logs a startup warning if `ADMIN_KEY` is empty or a well-known default.
* **Container** — the Docker image runs as an unprivileged user (`tomato`) and `.dockerignore` excludes `.env` from the build context.
* **API keys** — issued per team, stored only as SHA-256 hashes with a short display prefix; the raw key is shown exactly once at onboarding.
* **PII** — phone/email/Aadhaar/PAN redaction runs before requests are sent to providers and before anything is logged or traced.
* **Policy** — blocked topics per team are enforced before any provider work; budget/rate-limit violations return clear `429` responses.
* **Transport** — deployment puts TLS (reverse proxy) in front of the gateway; `/health` is exposed for load balancers without authentication.

## Technical trade-offs

* **In-process circuit breaker / rate counters (Redis for limits)** — breaker state is per-instance, which is sufficient for a two-day internal deploy; Redis already provides shared RPM/budget state, so horizontal scaling of limits works while breaker state stays advisory.
* **Postgres + pgvector for the cache** — one datastore fewer (no dedicated vector DB) at the cost of embedding-search throughput; fine at internal-gateway volumes.
* **SQLAlchemy async everywhere** — one ORM for app tables and tests; tests swap Postgres for SQLite (aiosqlite) and Redis for fakeredis, so the suite runs without real infrastructure or provider keys (providers are mocked with respx).
* **Cost accounting from a static catalog** — INR cost is estimated from catalog prices and the live USD→INR rate rather than parsing provider invoices; exact enough for budgets, not for billing.
* **Queue-based tracing with a bounded queue** — a slow DB fills the queue and new traces are dropped (counted in `trace_queue.dropped`, logged) instead of a user request ever blocking; the queue size is configurable.
* **Dockerfile stored as `Dockerfile.py`** — a workspace tooling constraint; compose points at it explicitly, and it can be renamed locally without any code change.
* **OpenAI-compatibility over full OpenAI parity** — the widely used surface (chat completions, streaming, tools, usage) is implemented; exotic endpoints are out of scope for the internal use case.
