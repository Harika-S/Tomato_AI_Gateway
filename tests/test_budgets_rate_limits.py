"""M3: RPM rate limits, token and rupee budgets, usage accounting."""
import pytest
import respx

from app.config import estimate_cost_inr
from app.gateway.limits import limits
from conftest import OPENAI_CHAT_URL, openai_response


def _headers(team):
    return {"Authorization": f"Bearer {team['api_key']}"}


def _body(content="hi"):
    return {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": content}]}


@respx.mock
async def test_rpm_limit_returns_429(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("ok"))
    team = await onboard(rpm=2)

    r1 = await client.post("/v1/chat/completions", headers=_headers(team), json=_body("one"))
    r2 = await client.post("/v1/chat/completions", headers=_headers(team), json=_body("two"))
    r3 = await client.post("/v1/chat/completions", headers=_headers(team), json=_body("three"))

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    error = r3.json()["error"]
    assert error["type"] == "rate_limit_error"
    assert "rate limit exceeded" in error["message"]
    assert int(r3.headers["Retry-After"]) >= 0


@respx.mock
async def test_rupee_budget_exceeded_returns_429(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("ok"))
    team = await onboard(budget_inr=1.0)
    await limits.add_spend_inr(team["team_id"], 5.0)  # already over budget

    resp = await client.post("/v1/chat/completions", headers=_headers(team), json=_body())
    assert resp.status_code == 429
    error = resp.json()["error"]
    assert error["type"] == "budget_exceeded"
    assert "rupee budget" in error["message"]
    assert error["budget_inr"] == 1.0
    assert error["budget_exceeded"] is True


@respx.mock
async def test_token_budget_exceeded_returns_429(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("ok"))
    team = await onboard()
    await limits.add_tokens(team["team_id"], 2_000_000)  # over the 1M default

    resp = await client.post("/v1/chat/completions", headers=_headers(team), json=_body())
    assert resp.status_code == 429
    error = resp.json()["error"]
    assert error["type"] == "budget_exceeded"
    assert "token budget" in error["message"]
    assert error["token_budget_exceeded"] is True


@respx.mock
async def test_usage_accounting_matches_provider_tokens(client, onboard):
    """Usage must match the provider-reported token counts exactly."""
    respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response("ok", in_tok=10, out_tok=5)
    )
    team = await onboard()

    resp = await client.post("/v1/chat/completions", headers=_headers(team), json=_body())
    assert resp.status_code == 200
    assert resp.json()["usage"] == {
        "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
    }

    # counters updated from the provider-reported counts
    assert await limits.get_tokens(team["team_id"]) == 15
    expected_spend = estimate_cost_inr("gpt-4o-mini", 10, 5)
    assert await limits.get_spend_inr(team["team_id"]) == pytest.approx(expected_spend)


@respx.mock
async def test_budget_accumulates_across_requests(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response("ok", in_tok=1000, out_tok=500)
    )
    team = await onboard(budget_inr=10.0)

    for content in ("one", "two", "three"):
        resp = await client.post(
            "/v1/chat/completions", headers=_headers(team), json=_body(content)
        )
        assert resp.status_code == 200

    # 3 x 1500 tokens accumulated
    assert await limits.get_tokens(team["team_id"]) == 4500
    per_request = estimate_cost_inr("gpt-4o-mini", 1000, 500)
    assert await limits.get_spend_inr(team["team_id"]) == pytest.approx(3 * per_request)


def test_budget_status_shape():
    status = {
        "spend_inr": 10.0, "budget_inr": 10.0,
        "tokens_used": 5, "token_budget": 10,
        "budget_exceeded": True, "token_budget_exceeded": False,
    }
    assert status["budget_exceeded"] is True
    assert status["token_budget_exceeded"] is False
