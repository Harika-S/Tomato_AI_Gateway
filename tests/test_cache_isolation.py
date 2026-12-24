"""M4: semantic cache — similarity threshold, TTL, team isolation,
model + prompt-version awareness, hit/miss metrics."""
import asyncio

import respx

from app.cache.semantic_cache import _MemoryBackend, semantic_cache
from app.config import settings
from app.prompts import registry as prompt_registry
from app.database import SessionLocal
from conftest import (OPENAI_CHAT_URL, OPENAI_EMBED_URL, ADMIN_HEADERS,
                      embeddings_response, openai_response)


def _enable_cache(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)


# ------------------------------------------------------------------
# memory backend semantics (unit)
# ------------------------------------------------------------------


async def test_backend_hit_on_identical_embedding():
    backend = _MemoryBackend()
    await backend.store([1.0, 0.0], 1, "m", "", {"content": "x"})
    hit = await backend.lookup([1.0, 0.0], 1, "m", "", 0.92, 3600)
    assert hit == {"content": "x"}


async def test_backend_similarity_threshold():
    backend = _MemoryBackend()
    await backend.store([1.0, 0.0], 1, "m", "", {"content": "x"})
    # orthogonal embedding -> similarity 0, below any reasonable threshold
    assert await backend.lookup([0.0, 1.0], 1, "m", "", 0.92, 3600) is None
    # ... but passes with a permissive threshold
    assert await backend.lookup([0.0, 1.0], 1, "m", "", 0.0, 3600) == {"content": "x"}


async def test_backend_ttl_expiry():
    backend = _MemoryBackend()
    await backend.store([1.0], 1, "m", "", {"content": "x"})
    assert await backend.lookup([1.0], 1, "m", "", 0.9, 0.05) == {"content": "x"}
    await asyncio.sleep(0.06)
    assert await backend.lookup([1.0], 1, "m", "", 0.9, 0.05) is None


async def test_backend_isolation():
    """Team, model and prompt version must all match for a hit."""
    backend = _MemoryBackend()
    await backend.store([1.0], 1, "gpt-4o-mini", "p:v1", {"content": "x"})
    assert await backend.lookup([1.0], 2, "gpt-4o-mini", "p:v1", 0.9, 3600) is None      # other team
    assert await backend.lookup([1.0], 1, "gpt-4o", "p:v1", 0.9, 3600) is None           # other model
    assert await backend.lookup([1.0], 1, "gpt-4o-mini", "p:v2", 0.9, 3600) is None     # other prompt version
    assert await backend.lookup([1.0], 1, "gpt-4o-mini", "p:v1", 0.9, 3600) == {"content": "x"}


async def test_backend_clear_is_team_scoped():
    backend = _MemoryBackend()
    await backend.store([1.0], 1, "m", "", {"content": "x"})
    await backend.store([1.0], 2, "m", "", {"content": "y"})
    await backend.clear(team_id=1)
    assert await backend.lookup([1.0], 1, "m", "", 0.9, 3600) is None
    assert await backend.lookup([1.0], 2, "m", "", 0.9, 3600) == {"content": "y"}


# ------------------------------------------------------------------
# through the gateway API
# ------------------------------------------------------------------


@respx.mock
async def test_second_identical_request_is_a_cache_hit(client, onboard, monkeypatch):
    _enable_cache(monkeypatch)
    embed_route = respx.post(OPENAI_EMBED_URL).mock(
        return_value=embeddings_response([1.0, 0.0])
    )
    chat_route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response("tomato answer")
    )
    team = await onboard()
    headers = {"Authorization": f"Bearer {team['api_key']}"}
    body = {"model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "what is a tomato?"}]}

    r1 = await client.post("/v1/chat/completions", headers=headers, json=body)
    r2 = await client.post("/v1/chat/completions", headers=headers, json=body)

    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.headers["X-Tomato-Cache"] == "miss"
    assert r2.headers["X-Tomato-Cache"] == "hit"
    assert r2.headers["X-Tomato-Provider"] == "cache"
    assert r2.json()["choices"][0]["message"]["content"] == "tomato answer"
    # the provider was called exactly once: the second answer came from cache
    assert chat_route.call_count == 1
    metrics = semantic_cache.metrics()
    assert metrics["hits"] == 1
    assert metrics["misses"] == 1
    assert metrics["hit_rate"] == 0.5


@respx.mock
async def test_cache_never_leaks_across_teams(client, onboard, monkeypatch):
    """Team B must not receive team A's cached answer."""
    _enable_cache(monkeypatch)
    respx.post(OPENAI_EMBED_URL).mock(
        return_value=embeddings_response([1.0, 0.0])
    )
    chat_route = respx.post(OPENAI_CHAT_URL).mock(side_effect=[
        openai_response("answer for team A"),
        openai_response("answer for team B"),
    ])
    team_a = await onboard(name="cache-team-a")
    team_b = await onboard(name="cache-team-b")
    body = {"model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "what is a tomato?"}]}

    ra = await client.post("/v1/chat/completions",
                           headers={"Authorization": f"Bearer {team_a['api_key']}"},
                           json=body)
    rb = await client.post("/v1/chat/completions",
                           headers={"Authorization": f"Bearer {team_b['api_key']}"},
                           json=body)

    assert ra.headers["X-Tomato-Cache"] == "miss"
    assert rb.headers["X-Tomato-Cache"] == "miss"  # isolated: no hit for team B
    assert rb.json()["choices"][0]["message"]["content"] == "answer for team B"
    assert chat_route.call_count == 2


@respx.mock
async def test_cache_is_model_aware(client, onboard, monkeypatch):
    _enable_cache(monkeypatch)
    respx.post(OPENAI_EMBED_URL).mock(
        return_value=embeddings_response([1.0, 0.0])
    )
    chat_route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response("some answer")
    )
    team = await onboard()
    headers = {"Authorization": f"Bearer {team['api_key']}"}
    base = {"messages": [{"role": "user", "content": "what is a tomato?"}]}

    r_mini_1 = await client.post("/v1/chat/completions", headers=headers,
                                 json={**base, "model": "gpt-4o-mini"})
    r_mini_2 = await client.post("/v1/chat/completions", headers=headers,
                                 json={**base, "model": "gpt-4o-mini"})
    r_4o = await client.post("/v1/chat/completions", headers=headers,
                             json={**base, "model": "gpt-4o"})

    assert r_mini_1.headers["X-Tomato-Cache"] == "miss"
    assert r_mini_2.headers["X-Tomato-Cache"] == "hit"       # same model: hit
    assert r_4o.headers["X-Tomato-Cache"] == "miss"          # other model: miss
    assert chat_route.call_count == 2


@respx.mock
async def test_cache_is_prompt_version_aware(client, onboard, monkeypatch):
    _enable_cache(monkeypatch)
    respx.post(OPENAI_EMBED_URL).mock(
        return_value=embeddings_response([1.0, 0.0])
    )
    chat_route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response("some answer")
    )

    # create a prompt with two versions
    resp = await client.post("/api/prompts", headers=ADMIN_HEADERS,
                             json={"name": "persona", "template": "V1 template"})
    assert resp.status_code == 200
    resp = await client.post("/api/prompts/persona/versions", headers=ADMIN_HEADERS,
                             json={"template": "V2 template"})
    assert resp.json()["version"] == 2

    team = await onboard()
    headers = {"Authorization": f"Bearer {team['api_key']}"}
    base = {"model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": {"name": "persona", "variables": {}}}

    r_v1 = await client.post("/v1/chat/completions", headers=headers,
                             json={**base, "prompt": {"name": "persona", "version": 1, "variables": {}}})
    r_v1_again = await client.post("/v1/chat/completions", headers=headers,
                                   json={**base, "prompt": {"name": "persona", "version": 1, "variables": {}}})
    r_v2 = await client.post("/v1/chat/completions", headers=headers,
                             json={**base, "prompt": {"name": "persona", "version": 2, "variables": {}}})

    assert r_v1.headers["X-Tomato-Cache"] == "miss"
    assert r_v1_again.headers["X-Tomato-Cache"] == "hit"
    assert r_v2.headers["X-Tomato-Cache"] == "miss"  # different prompt version
    assert chat_route.call_count == 2


async def test_cache_disabled_by_setting(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", False)
    assert semantic_cache.enabled is False
    monkeypatch.setattr(settings, "cache_enabled", True)
    assert semantic_cache.enabled is True  # OPENAI_API_KEY is set in tests


async def test_registry_render_still_importable():
    """Sanity: prompt registry used by the cache labels is importable."""
    assert callable(prompt_registry.render)
