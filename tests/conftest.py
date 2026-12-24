"""Shared fixtures for the Tomato AI Gateway test suite.

Environment variables are configured BEFORE any app import, so every
module-level singleton (DB engine, router, limits, semantic cache) is built
against the test configuration: SQLite, in-memory rate-limit counters and
fake provider hosts. Provider HTTP is mocked per test with respx — no real
LLM calls are made and no real credentials are needed.
"""
import asyncio
import json
import os
import tempfile

_TEST_DB = os.path.join(tempfile.gettempdir(), f"tomato_test_{os.getpid()}.db")
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TEST_DB}"
os.environ["DASHBOARD_DATABASE_URL"] = f"sqlite:///{_TEST_DB}"
os.environ["REDIS_URL"] = ""                     # in-memory rate-limit/budget counters
os.environ["OPENAI_API_KEY"] = "sk-test-openai"   # enables the cache in cache tests
os.environ["ANTHROPIC_API_KEY"] = "sk-test-anthropic"
os.environ["OPENAI_BASE_URL"] = "https://openai.test/v1"
os.environ["ANTHROPIC_BASE_URL"] = "https://anthropic.test"
os.environ["GATEWAY_PUBLIC_URL"] = "http://gateway.test"
os.environ["ADMIN_KEY"] = "test-admin-key"
os.environ["CACHE_ENABLED"] = "false"             # cache tests opt in explicitly
os.environ["MAX_RETRIES"] = "2"
os.environ["RETRY_BACKOFF_BASE_SECONDS"] = "0.01"
os.environ["PROVIDER_TIMEOUT_SECONDS"] = "10"

import httpx  # noqa: E402
import pytest_asyncio  # noqa: E402
import respx  # noqa: E402
from sqlalchemy import delete, select  # noqa: E402

from app.agent.tools import reset_mock_db  # noqa: E402
from app.cache.semantic_cache import _MemoryBackend, semantic_cache  # noqa: E402
from app.config import settings  # noqa: E402
from app.database import Base, SessionLocal, engine  # noqa: E402
from app.gateway.limits import _MemoryStore, limits  # noqa: E402
from app.main import app as fastapi_app  # noqa: E402
from app.models import (ApiKey, CacheEntry, EvalDataset, EvalItem, EvalJob,  # noqa: E402
                        EvalResult, Prompt, PromptVersion, Team, Trace,
                        UsageRecord)
from app.routing.router import (CircuitBreaker, ProviderHealth,  # noqa: E402
                                 router as model_router)
from app.tracing.tracer import trace_queue  # noqa: E402

OPENAI_CHAT_URL = "https://openai.test/v1/chat/completions"
OPENAI_EMBED_URL = "https://openai.test/v1/embeddings"
ANTHROPIC_URL = "https://anthropic.test/v1/messages"
ADMIN_HEADERS = {"X-Admin-Key": "test-admin-key"}

# ------------------------------------------------------------------
# provider mock builders (tests never call real providers)
# ------------------------------------------------------------------


def openai_response(content="Hello!", tool_calls=None, in_tok=10, out_tok=5,
                    status=200, model="gpt-4o-mini"):
    """An OpenAI chat-completion response as the gateway expects it."""
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    body = {
        "id": "chatcmpl-test", "object": "chat.completion", "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": message,
                     "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok,
                  "total_tokens": in_tok + out_tok},
    }
    return httpx.Response(status, json=body)


def anthropic_response(text="Hi from Claude", in_tok=8, out_tok=4, status=200,
                       model="claude-3-5-haiku-latest"):
    """An Anthropic Messages response as the gateway expects it."""
    body = {
        "id": "msg_test", "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
    }
    return httpx.Response(status, json=body)


def embeddings_response(vec=None):
    """An OpenAI embeddings response (semantic cache)."""
    vec = vec if vec is not None else [1.0, 0.0]
    body = {"object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": vec}],
            "model": settings.embedding_model,
            "usage": {"prompt_tokens": 1, "total_tokens": 1}}
    return httpx.Response(200, json=body)


def openai_stream_body(text="Hi there"):
    """SSE body for a streamed OpenAI chat completion."""
    chunks = [
        {"id": "chatcmpl-s", "object": "chat.completion.chunk", "created": 1,
         "model": "gpt-4o-mini",
         "choices": [{"index": 0, "delta": {"role": "assistant"},
                      "finish_reason": None}]},
        {"id": "chatcmpl-s", "object": "chat.completion.chunk", "created": 1,
         "model": "gpt-4o-mini",
         "choices": [{"index": 0, "delta": {"content": text},
                      "finish_reason": None}]},
        {"id": "chatcmpl-s", "object": "chat.completion.chunk", "created": 1,
         "model": "gpt-4o-mini",
         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    ]
    lines = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return lines + "data: [DONE]\n\n"


# ------------------------------------------------------------------
# fixtures
# ------------------------------------------------------------------


@pytest_asyncio.fixture(autouse=True)
async def clean_state():
    """Fresh database rows and reset singletons before every test."""
    # tables (the pgvector cache table does not exist on SQLite)
    tables = [t for t in Base.metadata.sorted_tables
              if t is not CacheEntry.__table__]
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=tables)
    async with SessionLocal() as db:
        for model in (EvalResult, EvalJob, EvalItem, EvalDataset,
                      PromptVersion, Prompt, UsageRecord, Trace, ApiKey, Team):
            await db.execute(delete(model))
        await db.commit()

    # rate-limit / budget counters
    limits._store = _MemoryStore()
    limits._use_redis = False

    # semantic cache (memory backend on SQLite)
    semantic_cache._backend = _MemoryBackend()
    semantic_cache.hits = 0
    semantic_cache.misses = 0

    # routing state: fresh circuit breakers and provider health
    for name in model_router.providers:
        model_router.breakers[name] = CircuitBreaker()
        model_router.health[name] = ProviderHealth()

    # trace queue
    trace_queue.queue = asyncio.Queue(maxsize=trace_queue.queue.maxsize)
    trace_queue.dropped = 0

    # mock orders database for the refund agent
    reset_mock_db()

    yield

    # drain anything the test left behind so nothing leaks into the next one
    while not trace_queue.queue.empty():
        trace_queue.queue.get_nowait()
        trace_queue.queue.task_done()


@pytest_asyncio.fixture
async def client():
    """HTTP client wired straight to the FastAPI app (no live server)."""
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport,
                                 base_url="http://gateway.test") as c:
        yield c


@pytest_asyncio.fixture
async def onboard(client):
    """Onboard a team through the exact contract endpoint.

    Returns the JSON: {api_key, team_id, team_name}."""
    async def _onboard(**overrides):
        body = {"rpm": 60, "budget_inr": 500.0, "blocked_topics": []}
        body.update(overrides)
        resp = await client.post("/api/eval/team", json=body)
        resp.raise_for_status()
        return resp.json()
    return _onboard


async def poll_until(predicate, timeout=10.0, interval=0.05):
    """Await an async predicate until it is true or the timeout expires."""
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if await predicate():
            return True
        await asyncio.sleep(interval)
    return await predicate()
