"""M2: routing strategies, provider fallback on 429/5xx/timeout,
exponential-backoff retries, and usage/cost accounting for fallbacks."""
import httpx
import pytest
import respx
from sqlalchemy import select

from app.config import estimate_cost_inr
from app.database import SessionLocal
from app.models import Trace
from app.routing.router import router as model_router
from conftest import ANTHROPIC_URL, OPENAI_CHAT_URL, anthropic_response, openai_response


def test_cheapest_strategy_picks_gpt_4o_mini():
    decision = model_router.decide("auto", "cheapest")
    assert (decision.provider, decision.model) == ("openai", "gpt-4o-mini")


def test_best_strategy_picks_highest_quality():
    decision = model_router.decide("auto", "best")
    assert decision.model == "claude-3-5-sonnet-latest"  # quality 9.5
    assert decision.provider == "anthropic"


def test_fastest_strategy_uses_provider_health():
    # anthropic just answered fast -> it should win
    model_router.health["anthropic"].record(50.0, ok=True)
    decision = model_router.decide("auto", "fastest")
    assert decision.provider == "anthropic"
    # now openai is even faster -> it should win
    model_router.health["openai"].record(20.0, ok=True)
    decision = model_router.decide("auto", "fastest")
    assert decision.provider == "openai"


def test_explicit_model_routes_to_its_provider():
    decision = model_router.decide("gpt-4o", "cheapest")
    assert (decision.provider, decision.model) == ("openai", "gpt-4o")
    decision = model_router.decide("claude-3-5-haiku-latest", "cheapest")
    assert (decision.provider, decision.model) == ("anthropic", "claude-3-5-haiku-latest")


def test_candidates_are_ordered_for_fallback():
    decision = model_router.decide("auto", "cheapest")
    assert len(decision.candidates) >= 2
    assert decision.candidates[0] == ("openai", "gpt-4o-mini")


@respx.mock
async def test_team_strategy_routes_via_api(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("cheap and cheerful"))
    team = await onboard(routing_strategy="cheapest")
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Provider"] == "openai"
    assert resp.headers["X-Tomato-Model"] == "gpt-4o-mini"
    assert resp.headers["X-Tomato-Fallback"] == "false"


@respx.mock
async def test_unknown_model_routes_by_team_policy(client, onboard):
    """Unknown model names behave like "auto": team policy decides."""
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("ok"))
    team = await onboard(routing_strategy="cheapest")
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "some-unknown-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Model"] == "gpt-4o-mini"


@respx.mock
async def test_fallback_on_http_429(client, onboard):
    openai_route = respx.post(OPENAI_CHAT_URL).mock(side_effect=[
        httpx.Response(429, json={"error": "rate limited"}),
        httpx.Response(429, json={"error": "rate limited"}),
    ])
    anthropic_route = respx.post(ANTHROPIC_URL).mock(
        return_value=anthropic_response("Claude says hi")
    )
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Provider"] == "anthropic"
    assert resp.headers["X-Tomato-Fallback"] == "true"
    assert resp.json()["choices"][0]["message"]["content"] == "Claude says hi"
    # retried with exponential backoff before giving up (MAX_RETRIES = 2)
    assert openai_route.call_count == 2
    assert anthropic_route.call_count == 1


@respx.mock
async def test_fallback_on_http_500(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(side_effect=[
        httpx.Response(500, json={"error": "boom"}),
        httpx.Response(500, json={"error": "boom"}),
    ])
    anthropic_route = respx.post(ANTHROPIC_URL).mock(
        return_value=anthropic_response("from anthropic")
    )
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Provider"] == "anthropic"
    assert anthropic_route.call_count == 1


@respx.mock
async def test_fallback_on_timeout(client, onboard):
    import httpx

    respx.post(OPENAI_CHAT_URL).mock(side_effect=httpx.ReadTimeout("timed out"))
    respx.post(ANTHROPIC_URL).mock(return_value=anthropic_response("rescued"))
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Provider"] == "anthropic"
    assert resp.headers["X-Tomato-Fallback"] == "true"


@respx.mock
async def test_all_providers_failed_returns_502(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(500, json={"error": "boom"})
    )
    respx.post(ANTHROPIC_URL).mock(
        return_value=httpx.Response(500, json={"error": "boom"})
    )
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 502
    assert resp.json()["error"]["message"] == "all providers failed"


@respx.mock
async def test_fallback_usage_matches_provider_tokens(client, onboard):
    """After falling back, usage must match the provider that actually served."""
    respx.post(OPENAI_CHAT_URL).mock(side_effect=[
        httpx.Response(429, json={"error": "rate limited"}),
        httpx.Response(429, json={"error": "rate limited"}),
    ])
    respx.post(ANTHROPIC_URL).mock(
        return_value=anthropic_response("rescued", in_tok=8, out_tok=4)
    )
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    usage = resp.json()["usage"]
    assert usage == {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
    expected_cost = estimate_cost_inr("claude-3-5-haiku-latest", 8, 4)
    assert float(resp.headers["X-Tomato-Cost-Inr"]) == pytest.approx(expected_cost)
    assert resp.headers["X-Tomato-Model"] == "claude-3-5-haiku-latest"
