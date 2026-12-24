"""OpenAI provider: real HTTP calls to the OpenAI Chat Completions API."""
import json
import logging
from typing import Any, AsyncIterator, Optional

import httpx

from app.config import settings
from app.providers.base import BaseProvider, ProviderError, ProviderResult

logger = logging.getLogger("tomato.provider.openai")


class OpenAIProvider(BaseProvider):
    name = "openai"

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.api_key = api_key or settings.openai_api_key
        self.base_url = (base_url or settings.openai_base_url).rstrip("/")

    def supports(self, model: str) -> bool:
        return True  # any model name is forwarded to the OpenAI API

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _payload(
        self, messages, model, stream, tools=None, temperature=None, max_tokens=None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    @staticmethod
    def _raise_for_status(provider: str, resp: httpx.Response) -> None:
        if resp.status_code >= 400:
            raise ProviderError(provider, resp.status_code, resp.text[:500])

    async def _post(self, payload: dict) -> httpx.Response:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(settings.provider_timeout_seconds)
        ) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
        self._raise_for_status(self.name, resp)
        return resp

    async def chat(
        self, messages, model, tools=None, temperature=None, max_tokens=None
    ) -> ProviderResult:
        payload = self._payload(messages, model, False, tools, temperature, max_tokens)
        resp = await self._post(payload)
        data = resp.json()
        choice = data["choices"][0]
        message = choice["message"]
        usage = data.get("usage") or {}
        return ProviderResult(
            content=message.get("content"),
            tool_calls=message.get("tool_calls") or [],
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            finish_reason=choice.get("finish_reason", "stop"),
        )

    async def stream(
        self, messages, model, tools=None, temperature=None, max_tokens=None
    ) -> AsyncIterator[dict]:
        payload = self._payload(messages, model, True, tools, temperature, max_tokens)
        timeout = httpx.Timeout(settings.provider_timeout_seconds, read=None)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    raise ProviderError(self.name, resp.status_code, body[:500])
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError:
                        logger.warning("unparseable SSE line from openai: %r", data[:100])

    async def embed(self, text: str) -> list[float]:
        """Embeddings for the semantic cache (text-embedding-3-small)."""
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(settings.provider_timeout_seconds)
        ) as client:
            resp = await client.post(
                f"{self.base_url}/embeddings",
                headers=self._headers(),
                json={"model": settings.embedding_model, "input": text},
            )
        self._raise_for_status(self.name, resp)
        return resp.json()["data"][0]["embedding"]
