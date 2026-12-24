# AI Usage Log — Tomato AI Gateway

How AI assistance was used while building this project, and how every
AI-generated artifact was verified before being accepted.

## Summary

| Item | Usage |
| --- | --- |
| Code generation | All 40+ application modules, Docker, compose and docs were drafted with AI assistance (Genie Code) |
| Verification | Every module was read back and syntax-compiled; the behavior was verified with a 97-test pytest suite (no test was accepted until the whole suite passed) |
| LLM behaviour | No production code path fakes LLM responses — providers make real HTTP calls. Mocks are used only in tests (respx) and in the refund agent's orders database, as the spec allows |
| Credentials | No API keys, passwords or tokens are stored in the repo; everything comes from environment variables (see `.env.example`) |

## Session log

### Session 1 — scaffold and core gateway (M1)

* Project structure, `requirements.txt`, `.env.example`, `docker-compose.yml`, `Dockerfile`, `db/init.sql`.
* SQLAlchemy models (teams, API keys, usage records, traces, prompts, eval tables, cache entries), Pydantic schemas, config via pydantic-settings.
* `POST /v1/chat/completions` with SSE streaming, tool calling, per-team API keys, `POST /api/eval/team`, `GET /api/eval/providers`, `/health`.
* **Verified by:** importing the FastAPI app in tests; contract tests assert the exact request/response shapes from the spec.

### Session 2 — routing, resilience, budgets (M2/M3)

* cheapest/fastest/best routing, fallback on 429/5xx/timeout, exponential-backoff retries, circuit breaker (closed/open/half-open), provider health tracking, chaos header.
* RPM rate limits, token + rupee budgets, usage accounting matched to provider token counts.
* **Verified by:** unit tests for the breaker state machine and strategies; API tests asserting 429 bodies, `Retry-After`, and that counters equal the provider-reported token counts.

### Session 3 — cache, guardrails, prompts, evals, tracing (M4–M7)

* pgvector semantic cache with in-memory fallback, similarity threshold + TTL, team/model/prompt-version isolation, hit/miss metrics.
* PII redaction (phone/email/Aadhaar/PAN), blocked topics, JSON-schema validation with one repair retry.
* Versioned prompt registry with variables and promotion without redeploy; background eval jobs (V1 vs V2, model vs model; accuracy/latency/cost).
* Async tracing through a bounded queue; trace store rows for every request.
* **Verified by:** cache isolation tests (a team never receives another team's cached answer), redaction tests asserting PII never reaches the mocked provider, eval tests asserting accuracy flips when V2 answers wrong, and trace tests asserting every field lands in the store without blocking the request.

### Session 4 — dashboard, refund agent, tests, docs (M7/M8)

* Streamlit dashboard (P50/P95 latency, error rate, requests, provider usage, spend by team, cache hit rate, fallback frequency, recent traces) and the agent chat UI.
* Refund agent over a mock orders DB (3 customers, 5 orders, refund records) that talks to LLMs **only** through the gateway and displays request traces.
* **Verified by:** agent tests inject an ASGI transport and assert every LLM call goes through `POST /v1/chat/completions`.

### Session 5 — test suite hardening

* First full pytest run: 83 passed / 14 failed. The failures were diagnosed and fixed:
  1. `app/main.py` included the wrong router object (`router` instead of `router_api`) — the app could not even import; fixed.
  2. SSE streaming read deltas from the wrong level of the provider chunk — streamed answers were empty; fixed.
  3. Trace worker passed a control flag (`usage_record`) into the `Trace` ORM model — no trace could persist; fixed.
  4. Eval runner did not pass the DB session into `_run_variant` — jobs always failed with `NameError`; fixed.
  5. `+91`-prefixed phone numbers were mis-redacted as Aadhaar; regexes corrected.
  6. Cache memory backend could never return a similarity-0 match; initialization fixed.
* Final result: **97 passed, 0 failed** (`pytest` in the project root).

## Bugs found by the tests that AI code review missed

The empty-test-suite state was caught by a read-only verification pass: all 10
test files were blank. Writing real tests then surfaced 6 genuine application
bugs (listed above), including one that prevented the app from importing at all.
This is the main reason the spec's testing requirement was treated as a
first-class milestone rather than an afterthought.
