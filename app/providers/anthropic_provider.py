"""Anthropic provider: real HTTP calls to the Anthropic Messages API,
with OpenAI <-> Anthropic translation for messages, tools, and SSE chunks."""
import json
import logging
from typing import Any, AsyncIterator, Optional

import httpx

from app.config import settings
from app.providers.base import BaseProvider, ProviderError, ProviderResult

logger = logging.getLogger("tomato.provider.anthropic")

ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.api_key = api_key or settings.anthropic_api_key
        self.base_url = (base_url or settings.anthropic_base_url).rstrip("/")

    def supports(self, model: str) -> bool:
        return "claude" in model

    # --- translation: OpenAI format in -> Anthropic format out ---

    def _translate_messages(self, messages: list[dict]) -> tuple[str, list[dict]]:
        system_parts: list[str] = []
        converted: list[dict] = []
        for msg in messages:
            role, content = msg.get("role"), msg.get("content") or ""
            if role == "system":
                system_parts.append(content)
            elif role == "user":
                converted.append({"role": "user", "content": content})
            elif role == "assistant":
                blocks: list[dict] = []
                if content:
                    blocks.append({"type": "text", "text": content})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id"),
                        "name": fn.get("name"),
                        "input": json.loads(fn.get("arguments") or "{}"),
                    })
                converted.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                converted.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": msg.get("tool_call_id"),
                        "content": content,
                    }],
                })
        return "\n\n".join(system_parts), converted

    @staticmethod
    def _translate_tools(tools: list[dict]) -> list[dict]:
        return [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters", {"type": "object"}),
            }
            for t in tools
        ]

    @staticmethod
    def _translate_response(data: dict) -> ProviderResult:
        """Anthropic Messages response -> OpenAI-shaped ProviderResult."""
        content = ""
        tool_calls: list[dict] = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                content += block.get("text", "")
            elif block.get("type") == "tool_use":
                tool_calls.append({
                    "id": block.get("id"),
                    "type": "function",
                    "function": {
                        "name": block.get("name"),
                        "arguments": json.dumps(block.get("input", {})),
                    },
                })
        usage = data.get("usage", {})
        finish = "tool_calls" if tool_calls else "stop"
        return ProviderResult(
            content=content or None,
            tool_calls=tool_calls,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            finish_reason=finish,
        )

    def _headers(self) -> dict:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

    def _payload(self, messages, model, stream, tools=None, temperature=None, max_tokens=None):
        system, converted = self._translate_messages(messages)
        payload: dict[str, Any] = {
            "model": model,
            "messages": converted,
            "max_tokens": max_tokens or 4096,
            "stream": stream,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = self._translate_tools(tools)
        if temperature is not None:
            payload["temperature"] = temperature
        return payload

    async def _post(self, payload: dict) -> httpx.Response:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(settings.provider_timeout_seconds)
        ) as client:
            resp = await client.post(
                f"{self.base_url}/v1/messages",
                headers=self._headers(),
                json=payload,
            )
        if resp.status_code >= 400:
            raise ProviderError(self.name, resp.status_code, resp.text[:500])
        return resp

    async def chat(
        self, messages, model, tools=None, temperature=None, max_tokens=None
    ) -> ProviderResult:
        payload = self._payload(messages, model, False, tools, temperature, max_tokens)
        resp = await self._post(payload)
        return self._translate_response(resp.json())

    async def stream(
        self, messages, model, tools=None, temperature=None, max_tokens=None
    ) -> AsyncIterator[dict]:
        """Stream Anthropic SSE and re-emit OpenAI-shaped chunk dicts."""
        payload = self._payload(messages, model, True, tools, temperature, max_tokens)
        timeout = httpx.Timeout(settings.provider_timeout_seconds, read=None)
        message_id = ""
        current_tool: dict = {}
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", f"{self.base_url}/v1/messages",
                headers=self._headers(), json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    raise ProviderError(self.name, resp.status_code, body[:500])
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    etype = event.get("type")
                    if etype == "message_start":
                        message_id = event["message"].get("id", "")
                    elif etype == "content_block_start":
                        block = event.get("content_block", {})
                        if block.get("type") == "tool_use":
                            current_tool = {
                                "index": event.get("index", 0),
                                "id": block.get("id"),
                                "type": "function",
                                "function": {"name": block.get("name"), "arguments": ""},
                            }
                    elif etype == "content_block_delta":
                        delta = event.get("delta", {})
                        if delta.get("type") == "text_delta":
                            yield {"id": message_id, "delta": {"content": delta.get("text", "")},
                                   "finish_reason": None, "usage": None}
                        elif delta.get("type") == "input_json_delta" and current_tool:
                            current_tool["function"]["arguments"] += delta.get("partial_json", "")
                    elif etype == "content_block_stop" and current_tool:
                        yield {"id": message_id, "delta": {"tool_calls": [current_tool]},
                               "finish_reason": None, "usage": None}
                        current_tool = {}
                    elif etype == "message_delta":
                        usage["completion_tokens"] = int(event.get("usage", {}).get("output_tokens", 0))
                        if not current_tool:
                            yield {"id": message_id, "delta": {},
                                   "finish_reason": "stop", "usage": None}
                    elif etype == "message_start_usage" or etype == "message_stop":
                        pass
                    elif etype == "error":
                        raise ProviderError(self.name, 500, str(event.get("error"))[:500])
        # final chunk carrying full usage accounting
        yield {"id": message_id, "delta": {}, "finish_reason": "stop", "usage": usage}
