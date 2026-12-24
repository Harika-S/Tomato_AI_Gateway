"""M1: SSE streaming and tool/function calling through the gateway."""
import json

import httpx
import respx

from conftest import OPENAI_CHAT_URL, openai_response, openai_stream_body

LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_order",
        "description": "Look up an order by id",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
}


@respx.mock
async def test_sse_streaming(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            content=openai_stream_body("Tomato!"),
            headers={"content-type": "text/event-stream"},
        )
    )
    team = await onboard()

    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "gpt-4o-mini", "stream": True,
              "messages": [{"role": "user", "content": "say tomato"}]},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["X-Tomato-Request-Id"].startswith("chatcmpl-")

        events = []
        saw_done = False
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                saw_done = True
                break
            events.append(json.loads(payload))

    assert saw_done, "stream must end with data: [DONE]"
    assert events, "stream must emit at least one chunk"
    assert all(e["object"] == "chat.completion.chunk" for e in events)
    # first chunk carries the role, chunks carry content, last carries usage
    assert events[0]["choices"][0]["delta"].get("role") == "assistant"
    streamed = "".join(
        e["choices"][0]["delta"].get("content") or "" for e in events
    )
    assert "Tomato!" in streamed
    assert events[-1]["usage"]["prompt_tokens"] == 3
    assert events[-1]["usage"]["total_tokens"] == 5
    assert events[-1]["choices"][0]["finish_reason"] == "stop"


@respx.mock
async def test_tool_calling_roundtrip(client, onboard):
    tool_calls = [{
        "id": "call_1", "type": "function",
        "function": {"name": "lookup_order",
                     "arguments": json.dumps({"order_id": "ORD-5001"})},
    }]
    route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response(None, tool_calls=tool_calls)
    )
    team = await onboard()

    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "gpt-4o-mini",
              "messages": [{"role": "user", "content": "Where is order ORD-5001?"}],
              "tools": [LOOKUP_TOOL]},
    )
    assert resp.status_code == 200
    data = resp.json()
    message = data["choices"][0]["message"]
    assert message["tool_calls"] == tool_calls
    assert data["choices"][0]["finish_reason"] == "tool_calls"
    assert data["usage"]["total_tokens"] == 15  # 10 + 5 from the provider mock

    # the tools were forwarded verbatim to the provider
    sent = json.loads(route.calls.last.request.content)
    assert sent["tools"] == [LOOKUP_TOOL]
    assert sent["model"] == "gpt-4o-mini"


@respx.mock
async def test_tool_result_message_roundtrip(client, onboard):
    """A follow-up request carrying the tool result flows through the API."""
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("Order is on its way"))
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "user", "content": "Where is order ORD-5001?"},
                {"role": "assistant", "content": None,
                 "tool_calls": [{"id": "call_1", "type": "function",
                                 "function": {"name": "lookup_order",
                                              "arguments": "{\"order_id\": \"ORD-5001\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1",
                 "content": "{\"status\": \"in_transit\"}"},
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Order is on its way"
