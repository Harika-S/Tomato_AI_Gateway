"""Provider abstraction: all providers speak OpenAI-format in and out."""
import abc
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional


class ProviderError(Exception):
    """Raised for HTTP 429/5xx/timeouts so the router can fall back."""

    def __init__(self, provider: str, status: int, message: str):
        self.provider = provider
        self.status = status
        self.message = message
        super().__init__(f"{provider} returned {status}: {message}")

    @property
    def fallbackable(self) -> bool:
        return self.status in (408, 429, 500, 502, 503, 504, 599)


@dataclass
class ProviderResult:
    """Normalized non-streaming result in OpenAI shapes."""
    content: Optional[str] = None
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = "stop"


class BaseProvider(abc.ABC):
    """A real LLM provider behind the gateway.

    Implementations make real HTTP calls with httpx; they never fake
    responses. Input/output is always normalized to OpenAI format.
    """

    name: str = "base"

    @abc.abstractmethod
    async def chat(
        self,
        messages: list[dict],
        model: str,
        tools: Optional[list[dict]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> ProviderResult:
        """Non-streaming completion."""

    @abc.abstractmethod
    def stream(
        self,
        messages: list[dict],
        model: str,
        tools: Optional[list[dict]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[dict]:
        """Streaming completion yielding OpenAI chunk dicts (with `usage`
        populated on the final chunk when the provider reports it)."""

    @abc.abstractmethod
    def supports(self, model: str) -> bool: ...

    async def embed(self, text: str) -> list[float]:
        raise NotImplementedError(f"{self.name} does not implement embeddings")
