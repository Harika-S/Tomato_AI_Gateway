"""M1/M3: API authentication and the exact control-plane contracts."""
import respx
from sqlalchemy import select

from app.database import SessionLocal
from app.models import Team
from conftest import OPENAI_CHAT_URL, openai_response


def _chat_body(content="hi"):
    return {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": content}]}


@respx.mock
async def test_missing_api_key_rejected(client):
    resp = await client.post("/v1/chat/completions", json=_chat_body())
    assert resp.status_code == 401
    assert resp.json()["detail"] == "missing API key"


@respx.mock
async def test_invalid_api_key_rejected(client):
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer tmt-does-not-exist"},
        json=_chat_body(),
    )
    assert resp.status_code == 401
    assert resp.json()["detail"] == "invalid API key"


@respx.mock
async def test_valid_bearer_key_accepted(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("Hello!"))
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json=_chat_body(),
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Hello!"
    assert resp.headers["X-Tomato-Provider"] == "openai"


@respx.mock
async def test_x_api_key_header_also_accepted(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("Hello!"))
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"X-Api-Key": team["api_key"]},
        json=_chat_body(),
    )
    assert resp.status_code == 200


@respx.mock
async def test_two_teams_have_isolated_keys(client, onboard):
    """Each team gets its own key; keys are per-team, not global."""
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("ok"))
    team_a = await onboard(name="team-a")
    team_b = await onboard(name="team-b")
    assert team_a["api_key"] != team_b["api_key"]
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team_b['api_key']}"},
        json=_chat_body(),
    )
    assert resp.status_code == 200


async def test_onboard_team_contract(client):
    """Exact spec body: {"rpm": 60, "budget_inr": 500, "blocked_topics": []}
    -> {"api_key": "..."}. All fields optional (empty body accepted)."""
    resp = await client.post(
        "/api/eval/team",
        json={"rpm": 60, "budget_inr": 500, "blocked_topics": []},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["api_key"].startswith("tmt_")

    resp_empty = await client.post("/api/eval/team", json={})
    assert resp_empty.status_code == 200
    assert resp_empty.json()["api_key"].startswith("tmt_")


async def test_onboard_applies_requested_limits(client):
    resp = await client.post(
        "/api/eval/team",
        json={"name": "limits-team", "rpm": 5, "budget_inr": 10.0,
              "blocked_topics": ["crypto"], "routing_strategy": "best"},
    )
    data = resp.json()
    async with SessionLocal() as db:
        team = await db.get(Team, data["team_id"])
    assert team.rpm == 5
    assert team.budget_inr == 10.0
    assert team.blocked_topics == ["crypto"]
    assert team.routing_strategy == "best"


async def test_list_providers_contract(client):
    """Exact spec: GET /api/eval/providers -> {"providers": [...]}"""
    resp = await client.get("/api/eval/providers")
    assert resp.status_code == 200
    assert resp.json() == {"providers": ["anthropic", "openai"]}


async def test_health_endpoint(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "tracing_queue" in body and "cache_backend" in body
