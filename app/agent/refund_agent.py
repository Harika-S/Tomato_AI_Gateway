"""M8: the Tomato refund-resolution agent.

The agent talks to LLMs ONLY through the gateway's /v1/chat/completions
(using tool calling), executes the mock-DB tools locally, and collects the
request trace ids for display.
"""
import json
import logging
from typing import Any, Optional

import httpx

from app.agent.tools import SYSTEM_PROMPT, TOOL_DEFINITIONS, TOOL_IMPLEMENTATIONS
from app.config import settings

logger = logging.getLogger("tomato.agent")

MAX_TOOL_ROUNDS = 6


class RefundAgent:
    """A conversational refund agent that loops tool calls through the gateway.

    `base_url`/`transport` are injectable so tests can point the agent at the
    ASGI app in-process instead of a live HTTP server.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        api_key: Optional[str] = None,
        model: str = "auto",
    ):
        self.base_url = (base_url or settings.gateway_public_url).rstrip("/")
        self._transport = transport
        self._api_key = api_key or settings.agent_api_key or None
        self.model = model
        self.request_traces: list[str] = []

    async def _ensure_api_key(self, client: httpx.AsyncClient) -> str:
        if self._api_key:
            return self._api_key
        # self-onboard through the exact contract endpoint
        resp = await client.post(f"{self.base_url}/api/eval/team",
                                json={"name": f"tomato-agent-{id(self):x}",
                                      "rpm": 600, "budget_inr": 1000})
        resp.raise_for_status()
        self._api_key = resp.json()["api_key"]
        return self._api_key

    async def _call_gateway(
        self, client: httpx.AsyncClient, messages: list[dict]
    ) -> dict:
        """One gateway call (never a direct provider call)."""
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": TOOL_DEFINITIONS,
        }
        resp = await client.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
        )
        request_id = resp.headers.get("X-Tomato-Request-Id")
        if request_id:
            self.request_traces.append(request_id)
        resp.raise_for_status()
        return resp.json()

    async def handle(self, question: str) -> dict[str, Any]:
        """Answer a customer refund question.

        Returns {answer, tool_calls: [{name, arguments, result}], traces}.
        """
        async with httpx.AsyncClient(
            timeout=120.0, transport=self._transport
        ) as client:
            await self._ensure_api_key(client)
            messages: list[dict] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ]
            tool_calls_used: list[dict] = []

            for _round in range(MAX_TOOL_ROUNDS):
                data = await self._call_gateway(client, messages)
                message = data["choices"][0]["message"]
                if not message.get("tool_calls"):
                    return {
                        "answer": message.get("content") or "",
                        "tool_calls": tool_calls_used,
                        "traces": list(self.request_traces),
                    }

                messages.append(message)  # assistant tool_calls message
                for tool_call in message["tool_calls"]:
                    fn = tool_call["function"]
                    name = fn["name"]
                    try:
                        arguments = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        arguments = {}
                    impl = TOOL_IMPLEMENTATIONS.get(name)
                    result = ("unknown tool" if impl is None else impl(**arguments))
                    tool_calls_used.append({
                        "name": name, "arguments": arguments,
                        "result": result,
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.get("id"),
                        "content": json.dumps(result),
                    })

            return {
                "answer": "I reached the tool-call limit; a human agent will follow up.",
                "tool_calls": tool_calls_used,
                "traces": list(self.request_traces),
            }
