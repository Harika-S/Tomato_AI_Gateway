"""M7/M8: asynchronous tracing (never blocks requests) and the refund agent."""
import json
import time

import httpx
import respx
from sqlalchemy import select

from app.agent import tools as agent_tools
from app.agent.refund_agent import RefundAgent
from app.database import SessionLocal
from app.main import app as fastapi_app
from app.models import Team, Trace, UsageRecord
from app.tracing.tracer import trace_queue
from conftest import OPENAI_CHAT_URL, openai_response, poll_until

ORDER_TOOL_CALL = [{
    "id": "call_1", "type": "function",
    "function": {"name": "get_order_status",
                 "arguments": json.dumps({"order_id": "ORD-5001"})},
}]


def _headers(team):
    return {"Authorization": f"Bearer {team['api_key']}"}


# ------------------------------------------------------------------
# asynchronous tracing
# ------------------------------------------------------------------


async def test_record_is_non_blocking():
    """record() uses put_nowait: 1000 enqueues must be instant."""
    started = time.perf_counter()
    for i in range(1000):
        trace_queue.record(request_id=f"stress-{i}", team_id=1)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0
    assert trace_queue.size() == 1000


async def test_full_queue_drops_instead_of_blocking():
    trace_queue.queue = __import__("asyncio").Queue(maxsize=1)
    trace_queue.record(request_id="first")
    trace_queue.record(request_id="second")  # must not raise
    assert trace_queue.dropped == 1


@respx.mock
async def test_trace_persisted_asynchronously(client, onboard):
    """Gateway -> queue -> trace store, with every required field."""
    respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response("hello", in_tok=10, out_tok=5)
    )
    await trace_queue.start()
    try:
        team = await onboard(name="traced-team")
        resp = await client.post(
            "/v1/chat/completions",
            headers=_headers(team),
            json={"model": "gpt-4o-mini",
                  "messages": [{"role": "user", "content": "trace me"}]},
        )
        assert resp.status_code == 200
        request_id = resp.headers["X-Tomato-Request-Id"]

        # the user request returned before the trace was even written;
        # now wait for the background writer to drain the queue
        assert await trace_queue.wait_drained(timeout=5)

        async with SessionLocal() as db:
            trace = (await db.execute(
                select(Trace).where(Trace.request_id == request_id)
            )).scalar_one()
            usage = (await db.execute(
                select(UsageRecord).where(UsageRecord.request_id == request_id)
            )).scalar_one()

        assert trace.team_id == team["team_id"]
        assert trace.team_name == "traced-team"
        assert trace.route == "cheapest"
        assert trace.provider == "openai"
        assert trace.model == "gpt-4o-mini"
        assert trace.input_tokens == 10
        assert trace.output_tokens == 5
        assert trace.cost_inr > 0
        assert trace.latency_ms >= 0
        assert trace.cache_hit is False
        assert trace.fallback_used is False
        assert trace.status_code == 200
        assert trace.error == ""
        # usage accounting matches provider token counts
        assert usage.input_tokens == 10
        assert usage.output_tokens == 5
        assert usage.cost_inr == trace.cost_inr
    finally:
        await trace_queue.stop()


@respx.mock
async def test_failed_request_is_traced(client, onboard):
    """An all-providers-failed request is traced with the error details."""
    respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(500, json={"error": "boom"})
    )
    respx.post("https://anthropic.test/v1/messages").mock(
        return_value=httpx.Response(500, json={"error": "boom"})
    )
    await trace_queue.start()
    try:
        team = await onboard()
        resp = await client.post(
            "/v1/chat/completions",
            headers=_headers(team),
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 502
        request_id = resp.headers["X-Tomato-Request-Id"]
        assert await trace_queue.wait_drained(timeout=5)

        async with SessionLocal() as db:
            trace = (await db.execute(
                select(Trace).where(Trace.request_id == request_id)
            )).scalar_one()
        assert trace.status_code == 502
        assert "all providers failed" in trace.error
    finally:
        await trace_queue.stop()


# ------------------------------------------------------------------
# refund policy tools over the mock orders database
# ------------------------------------------------------------------


def test_refund_eligibility_rules():
    agent_tools.reset_mock_db()
    eligible = agent_tools.check_refund_eligibility("ORD-5001")  # delivered, 5 days
    assert eligible["eligible"] is True
    assert eligible["refund_amount_inr"] == 1849.0

    too_old = agent_tools.check_refund_eligibility("ORD-5002")  # 45 days ago
    assert too_old["eligible"] is False
    assert any("window" in r for r in too_old["reasons"])

    in_transit = agent_tools.check_refund_eligibility("ORD-5003")
    assert in_transit["eligible"] is False
    assert any("in_transit" in r for r in in_transit["reasons"])

    already = agent_tools.check_refund_eligibility("ORD-5004")  # REF-9001 exists
    assert already["eligible"] is False
    assert any("already been refunded" in r for r in already["reasons"])

    missing = agent_tools.check_refund_eligibility("ORD-9999")
    assert missing["eligible"] is False


def test_create_refund_and_order_status():
    agent_tools.reset_mock_db()
    created = agent_tools.create_refund("ORD-5001", "customer request")
    assert created["created"] is True
    assert created["refund_id"].startswith("REF-")
    assert created["amount_inr"] == 1849.0

    # the order now shows as refunded and a second refund is refused
    assert agent_tools.get_order_status("ORD-5001")["already_refunded"] is True
    assert agent_tools.create_refund("ORD-5001", "again")["created"] is False


def test_customer_lookup():
    agent_tools.reset_mock_db()
    found = agent_tools.get_customer_orders("priya.sharma@example.com")
    assert found["found"] is True
    assert found["customer_id"] == "CUST-1001"
    assert [o["order_id"] for o in found["orders"]] == ["ORD-5001", "ORD-5002"]
    assert agent_tools.get_customer_orders("nobody@nowhere.com")["found"] is False


# ------------------------------------------------------------------
# the refund agent itself (LLM calls ONLY through the gateway)
# ------------------------------------------------------------------


@respx.mock
async def test_refund_agent_tool_loop_and_traces(client):
    """The agent looks up the order with tools, explains the decision and
    surfaces the gateway request traces."""
    route = respx.post(OPENAI_CHAT_URL).mock(side_effect=[
        openai_response(None, tool_calls=ORDER_TOOL_CALL),      # asks to look up
        openai_response("Order ORD-5001 was delivered 5 days ago for Rs 1849, "
                        "so it is inside the 30-day window and eligible "
                        "for a full refund."),
    ])
    agent = RefundAgent(base_url="http://gateway.test",
                        transport=httpx.ASGITransport(app=fastapi_app),
                        model="gpt-4o-mini")
    result = await agent.handle("Can I get a refund for order ORD-5001?")

    assert "ORD-5001" in result["answer"]
    assert "refund" in result["answer"].lower()

    assert len(result["tool_calls"]) == 1
    tool = result["tool_calls"][0]
    assert tool["name"] == "get_order_status"
    assert tool["arguments"] == {"order_id": "ORD-5001"}
    assert tool["result"]["found"] is True
    assert tool["result"]["status"] == "delivered"

    # every LLM round-trip went through the gateway and left a trace id
    assert len(result["traces"]) == 2
    assert all(t.startswith("chatcmpl-") for t in result["traces"])
    assert route.call_count == 2
    # the provider saw the agent's system prompt — proof the loop ran through
    # the gateway pipeline (guardrails, routing, tracing), not a direct call
    first_call = json.loads(route.calls[0].request.content)
    assert first_call["messages"][0]["role"] == "system"
    assert first_call["tools"]  # tools were forwarded


@respx.mock
async def test_refund_agent_self_onboards(client):
    """With no pre-provisioned key, the agent onboards via /api/eval/team."""
    respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response("How can I help with your refund today?")
    )
    agent = RefundAgent(base_url="http://gateway.test",
                        transport=httpx.ASGITransport(app=fastapi_app),
                        model="gpt-4o-mini")
    result = await agent.handle("hello")
    assert result["answer"]
    assert result["traces"]

    async with SessionLocal() as db:
        teams = (await db.execute(select(Team))).scalars().all()
    assert any(t.name.startswith("tomato-agent-") for t in teams)


@respx.mock
async def test_refund_agent_never_bypasses_gateway(client):
    """The agent has no provider credentials: any LLM call it makes must go
    through POST /v1/chat/completions of the gateway."""
    seen_paths = []

    def record(request):
        seen_paths.append(request.url.path)
        return openai_response("answered")

    respx.post("https://openai.test/v1/chat/completions").mock(side_effect=record)
    agent = RefundAgent(base_url="http://gateway.test",
                        transport=httpx.ASGITransport(app=fastapi_app),
                        model="gpt-4o-mini")
    result = await agent.handle("hi")
    assert result["answer"] == "answered"
    # the only outbound LLM traffic is the provider call the gateway itself made
    assert set(seen_paths) == {"/v1/chat/completions"}


async def test_worker_survives_persist_failure(client, onboard):
    """A DB error while persisting one trace must not kill the worker; the
    next trace still lands in the store (queue failure handling)."""
    import app.tracing.tracer as tracer_mod

    class _BrokenSession:
        async def __aenter__(self):
            raise RuntimeError("db down")

        async def __aexit__(self, *exc):
            return False

    original = tracer_mod.SessionLocal
    team = await onboard()
    await trace_queue.start()
    try:
        tracer_mod.SessionLocal = lambda: _BrokenSession()
        trace_queue.record(
            request_id="boom-1", team_id=team["team_id"],
            team_name=team["team_name"], route="cheapest",
            provider="openai", model="gpt-4o-mini",
            input_tokens=1, output_tokens=1, cost_inr=0.0, latency_ms=1.0,
            cache_hit=False, fallback_used=False, status_code=200, error="",
        )
        assert await trace_queue.wait_drained(5) is True

        # worker must still be alive: restore the DB and persist another trace
        tracer_mod.SessionLocal = original
        trace_queue.record(
            request_id="ok-1", team_id=team["team_id"],
            team_name=team["team_name"], route="cheapest",
            provider="openai", model="gpt-4o-mini",
            input_tokens=1, output_tokens=1, cost_inr=0.0, latency_ms=1.0,
            cache_hit=False, fallback_used=False, status_code=200, error="",
        )
        assert await trace_queue.wait_drained(5) is True
    finally:
        tracer_mod.SessionLocal = original

    async with SessionLocal() as db:
        row = (await db.execute(
            select(Trace).where(Trace.request_id == "ok-1")
        )).scalar_one()
        assert row.provider == "openai"
        assert row.status_code == 200
