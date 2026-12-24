"""M2: circuit breaker (closed/open/half-open) and the exact chaos header."""
import time

import httpx
import respx

from app.routing.router import (CircuitBreaker, CircuitState, parse_chaos_header,
                                router as model_router)
from conftest import ANTHROPIC_URL, OPENAI_CHAT_URL, anthropic_response, openai_response


# ------------------------------------------------------------------
# circuit breaker state machine (unit)
# ------------------------------------------------------------------

def test_breaker_starts_closed_and_allows():
    breaker = CircuitBreaker(failure_threshold=3, reset_seconds=30)
    assert breaker.state == CircuitState.CLOSED
    assert breaker.allow() is True


def test_breaker_opens_after_consecutive_failures():
    breaker = CircuitBreaker(failure_threshold=3, reset_seconds=30)
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state == CircuitState.CLOSED  # below threshold
    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN
    assert breaker.allow() is False


def test_success_resets_failure_count():
    breaker = CircuitBreaker(failure_threshold=3, reset_seconds=30)
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()  # only 1 consecutive failure now
    assert breaker.state == CircuitState.CLOSED


def test_half_open_probe_then_close():
    breaker = CircuitBreaker(failure_threshold=1, reset_seconds=0.05)
    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN
    time.sleep(0.06)
    assert breaker.allow() is True          # probe allowed -> half-open
    assert breaker.state == CircuitState.HALF_OPEN
    breaker.record_success()               # probe succeeded -> closed
    assert breaker.state == CircuitState.CLOSED
    assert breaker.allow() is True


def test_half_open_probe_failure_reopens():
    breaker = CircuitBreaker(failure_threshold=1, reset_seconds=0.05)
    breaker.record_failure()
    time.sleep(0.06)
    assert breaker.allow() is True          # half-open probe
    breaker.record_failure()                # probe failed -> open again
    assert breaker.state == CircuitState.OPEN


def test_half_open_allows_only_one_probe_in_flight():
    """While the half-open probe is in flight, concurrent calls are rejected
    so a flapping provider is not hammered."""
    breaker = CircuitBreaker(failure_threshold=1, reset_seconds=0.05)
    breaker.record_failure()
    time.sleep(0.06)
    assert breaker.allow() is True          # first probe allowed
    assert breaker.allow() is False         # concurrent probe rejected
    assert breaker.allow() is False
    breaker.record_failure()                # probe failed -> open again
    assert breaker.state == CircuitState.OPEN
    time.sleep(0.06)
    assert breaker.allow() is True          # a fresh probe is allowed
    assert breaker.allow() is False         # ... and again only one at a time
    breaker.record_success()                # probe succeeded -> closed
    assert breaker.state == CircuitState.CLOSED
    assert breaker.allow() is True         # normal traffic flows


def test_breaker_status_shape():
    breaker = CircuitBreaker(failure_threshold=2, reset_seconds=30)
    breaker.record_failure()
    assert breaker.status == {"state": "closed", "failures": 1}


# ------------------------------------------------------------------
# chaos header parsing (exact contract)
# ------------------------------------------------------------------

def test_parse_chaos_header():
    assert parse_chaos_header(None) == set()
    assert parse_chaos_header("") == set()
    assert parse_chaos_header("fail-provider=openai") == {"openai"}
    assert parse_chaos_header("fail-provider=OpenAI") == {"openai"}  # lowercased
    assert parse_chaos_header("fail-provider=anthropic") == {"anthropic"}
    assert parse_chaos_header("fail-provider=openai, fail-provider=anthropic") == {
        "openai", "anthropic"
    }
    assert parse_chaos_header("unrelated-value") == set()


@respx.mock
async def test_chaos_header_treats_provider_as_failed(client, onboard):
    """X-Tomato-Chaos: fail-provider=<name> — even an explicit model request
    must route around the named provider."""
    openai_route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response("must not be used")
    )
    anthropic_route = respx.post(ANTHROPIC_URL).mock(
        return_value=anthropic_response("routed around the chaos")
    )
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {team['api_key']}",
            "X-Tomato-Chaos": "fail-provider=openai",
        },
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Provider"] == "anthropic"
    assert resp.json()["choices"][0]["message"]["content"] == "routed around the chaos"
    assert openai_route.call_count == 0
    assert anthropic_route.call_count == 1


@respx.mock
async def test_chaos_header_with_auto_model(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("must not be used"))
    anthropic_route = respx.post(ANTHROPIC_URL).mock(
        return_value=anthropic_response("picked instead")
    )
    team = await onboard(routing_strategy="cheapest")
    resp = await client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {team['api_key']}",
            "X-Tomato-Chaos": "fail-provider=openai",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Provider"] == "anthropic"
    assert anthropic_route.call_count == 1


@respx.mock
async def test_chaos_all_remaining_providers_fails(client, onboard):
    """Chaos on one provider + real failure of the other -> 502."""
    respx.post(ANTHROPIC_URL).mock(
        return_value=httpx.Response(500, json={"error": "boom"})
    )
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {team['api_key']}",
            "X-Tomato-Chaos": "fail-provider=openai",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 502
    assert resp.json()["error"]["message"] == "all providers failed"


@respx.mock
async def test_open_circuit_routes_around_provider(client, onboard):
    """A tripped breaker excludes the provider from routing, like chaos."""
    for _ in range(3):  # default CIRCUIT_FAILURE_THRESHOLD = 3
        model_router.breakers["openai"].record_failure()
    assert model_router.breakers["openai"].state == CircuitState.OPEN

    openai_route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response("must not be used")
    )
    respx.post(ANTHROPIC_URL).mock(return_value=anthropic_response("breaker rescue"))
    team = await onboard(routing_strategy="cheapest")
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Provider"] == "anthropic"
    assert openai_route.call_count == 0


@respx.mock
async def test_provider_health_tracks_latency_and_errors(client, onboard):
    """Health tracking feeds the fastest strategy with real latencies."""
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("ok"))
    team = await onboard()
    await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    openai_health = model_router.health["openai"]
    assert openai_health.total == 1
    assert openai_health.successes == 1
    assert openai_health.failures == 0
    assert openai_health.avg_latency_ms > 0
    assert openai_health.success_rate == 1.0
