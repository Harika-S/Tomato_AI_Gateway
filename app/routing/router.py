"""M2: model routing (cheapest / fastest / best / auto), retries with
exponential backoff, provider fallback, circuit breaker and health tracking.

Chaos support: the X-Tomato-Chaos: fail-provider=<name> header forces the
named provider to be treated as failed, so the gateway must route around it.
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import httpx

from app.config import MODEL_CATALOG, settings
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.base import BaseProvider, ProviderError
from app.providers.openai_provider import OpenAIProvider

logger = logging.getLogger("tomato.routing")


class CircuitState(str, Enum):
    CLOSED = "closed"      # healthy: requests flow
    OPEN = "open"          # tripped: requests are refused outright
    HALF_OPEN = "half_open"  # probing: one trial request allowed


class CircuitBreaker:
    """Per-provider circuit breaker (closed -> open -> half-open -> closed)."""

    def __init__(
        self,
        failure_threshold: int = settings.circuit_failure_threshold,
        reset_seconds: float = settings.circuit_reset_seconds,
    ):
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.opened_at: float = 0.0
        self._probe_in_flight = False

    def allow(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if time.monotonic() - self.opened_at >= self.reset_seconds:
                self.state = CircuitState.HALF_OPEN
                self._probe_in_flight = True
                return True  # single probe request
            return False
        # HALF_OPEN: exactly one probe in flight at a time. Concurrent calls
        # are rejected until the probe resolves (success closes the breaker,
        # failure re-opens it) so a flapping provider is not hammered.
        if self._probe_in_flight:
            return False
        self._probe_in_flight = True
        return True

    def record_success(self) -> None:
        self.failure_count = 0
        self._probe_in_flight = False
        self.state = CircuitState.CLOSED

    def record_failure(self) -> None:
        self.failure_count += 1
        self._probe_in_flight = False
        if self.state == CircuitState.HALF_OPEN or self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            self.opened_at = time.monotonic()

    @property
    def status(self) -> dict:
        return {"state": self.state.value, "failures": self.failure_count}


@dataclass
class ProviderHealth:
    """Rolling health/success tracking per provider."""

    total: int = 0
    successes: int = 0
    failures: int = 0
    latency_ema_ms: float = 0.0

    def record(self, latency_ms: float, ok: bool) -> None:
        self.total += 1
        if ok:
            self.successes += 1
        else:
            self.failures += 1
        alpha = 0.2
        self.latency_ema_ms = (1 - alpha) * self.latency_ema_ms + alpha * latency_ms

    @property
    def success_rate(self) -> float:
        return self.successes / self.total if self.total else 1.0

    @property
    def avg_latency_ms(self) -> float:
        return self.latency_ema_ms if self.total else 10_000.0


@dataclass
class RouteDecision:
    provider: str
    model: str
    candidates: list = field(default_factory=list)  # [(provider, model), ...] fallback order
    strategy: str = ""


@dataclass
class ExecutionOutcome:
    provider: str
    model: str
    result: object = None             # ProviderResult for non-stream calls
    attempts: list = field(default_factory=list)  # [{provider, error}] failures along the way
    fallback_used: bool = False
    retries_used: int = 0


class AllProvidersFailedError(Exception):
    def __init__(self, attempts: list):
        self.attempts = attempts
        super().__init__("all providers failed: " + "; ".join(
            f"{a['provider']}={a['error']}" for a in attempts
        ))


class ModelRouter:
    """Routes a requested model to an ordered list of (provider, model)
    candidates, then executes with retries, backoff and fallback."""

    def __init__(self):
        self.providers: dict[str, BaseProvider] = {
            "openai": OpenAIProvider(),
            "anthropic": AnthropicProvider(),
        }
        self.breakers: dict[str, CircuitBreaker] = {
            name: CircuitBreaker() for name in self.providers
        }
        self.health: dict[str, ProviderHealth] = {
            name: ProviderHealth() for name in self.providers
        }

    # --- candidate selection ---

    def _candidates_for_strategy(self, strategy: str, exclude: set[str]) -> list[tuple]:
        pool = [
            (meta["provider"], model)
            for model, meta in MODEL_CATALOG.items()
            if meta["provider"] not in exclude
        ]
        if strategy == "cheapest":
            pool.sort(key=lambda m: MODEL_CATALOG[m[1]]["input_usd_per_mtok"] + MODEL_CATALOG[m[1]]["output_usd_per_mtok"])
        elif strategy == "fastest":
            pool.sort(key=lambda m: self.health[m[0]].avg_latency_ms or MODEL_CATALOG[m[1]]["avg_latency_ms"])
        elif strategy == "best":
            pool.sort(key=lambda m: -MODEL_CATALOG[m[1]]["quality"])
        else:  # unknown strategy -> cheapest
            pool.sort(key=lambda m: MODEL_CATALOG[m[1]]["input_usd_per_mtok"])
        return pool

    def decide(
        self,
        requested_model: str,
        team_strategy: str = "cheapest",
        chaos_providers: Optional[set[str]] = None,
    ) -> RouteDecision:
        chaos = chaos_providers or set()
        unavailable = set(chaos)  # chaos forces these providers to be treated as failed

        if requested_model in MODEL_CATALOG:
            provider = MODEL_CATALOG[requested_model]["provider"]
            primary = (provider, requested_model)
            if provider in unavailable:
                # chaos header treats this provider as failed: even an explicit
                # model request must route around it (spec: the gateway must
                # attempt another available provider)
                candidates = self._candidates_for_strategy(team_strategy, unavailable)
            else:
                others = self._candidates_for_strategy(team_strategy, unavailable | {provider})
                candidates = [primary] + [c for c in others if c != primary]
        else:
            # "auto" or unknown model name -> team policy
            candidates = self._candidates_for_strategy(team_strategy, unavailable)

        # drop candidates whose circuit is open (unless it is time to probe)
        viable = [c for c in candidates if self.breakers[c[0]].allow()]
        strategy = team_strategy if requested_model not in MODEL_CATALOG else requested_model
        return RouteDecision(
            provider=candidates[0][0] if candidates else "none",
            model=candidates[0][1] if candidates else "none",
            candidates=viable,
            strategy=strategy,
        )

    # --- execution with retry / backoff / fallback ---

    async def _call_provider(
        self,
        provider: BaseProvider,
        model: str,
        messages: list[dict],
        tools=None,
        temperature=None,
        max_tokens=None,
    ):
        return await provider.chat(
            messages, model, tools=tools, temperature=temperature, max_tokens=max_tokens
        )

    async def execute(
        self,
        requested_model: str,
        messages: list[dict],
        team_strategy: str = "cheapest",
        chaos_providers: Optional[set[str]] = None,
        tools=None,
        temperature=None,
        max_tokens=None,
    ) -> ExecutionOutcome:
        decision = self.decide(requested_model, team_strategy, chaos_providers)
        attempts: list[dict] = []
        fallback_used = False
        retries_used = 0

        if not decision.candidates:
            attempts.append({"provider": "none", "error": "no provider available (chaos/circuit)"})
            raise AllProvidersFailedError(attempts)

        for idx, (provider_name, model) in enumerate(decision.candidates):
            provider = self.providers[provider_name]
            breaker = self.breakers[provider_name]
            if not breaker.allow():
                attempts.append({"provider": provider_name, "error": "circuit open"})
                continue
            last_error: Optional[Exception] = None
            for attempt in range(settings.max_retries):
                start = time.monotonic()
                try:
                    result = await self._call_provider(
                        provider, model, messages, tools, temperature, max_tokens
                    )
                    latency_ms = (time.monotonic() - start) * 1000
                    self.health[provider_name].record(latency_ms, ok=True)
                    breaker.record_success()
                    return ExecutionOutcome(
                        provider=provider_name,
                        model=model,
                        result=result,
                        attempts=attempts,
                        fallback_used=fallback_used,
                        retries_used=retries_used,
                    )
                except (ProviderError, httpx.TimeoutException, httpx.TransportError) as exc:
                    latency_ms = (time.monotonic() - start) * 1000
                    status = getattr(exc, "status", 504)
                    last_error = exc
                    retries_used += 1
                    self.health[provider_name].record(latency_ms, ok=False)
                    if status in (408, 429, 500, 502, 503, 504):
                        delay = settings.retry_backoff_base_seconds * (2 ** attempt)
                        logger.warning(
                            "retry %s/%s on %s after %s (status=%s)",
                            attempt + 1, settings.max_retries, provider_name,
                            type(exc).__name__, status,
                        )
                        await asyncio.sleep(delay)
                        continue
                    break  # non-fallbackable error -> try next provider
            breaker.record_failure()
            attempts.append({"provider": provider_name, "error": str(last_error)})
            fallback_used = True

        raise AllProvidersFailedError(attempts)

    # --- streaming variant (fallback handled by the gateway wrapper) ---

    async def stream_execute(
        self,
        requested_model: str,
        messages: list[dict],
        team_strategy: str = "cheapest",
        chaos_providers: Optional[set[str]] = None,
        tools=None,
        temperature=None,
        max_tokens=None,
    ):
        """Yields (provider_name, model, chunk) tuples. On a fallbackable error
        before the first chunk, retries with the next candidate provider."""
        decision = self.decide(requested_model, team_strategy, chaos_providers)
        attempts: list[dict] = []
        fallback_used = False
        for provider_name, model in decision.candidates:
            provider = self.providers[provider_name]
            breaker = self.breakers[provider_name]
            if not breaker.allow():
                attempts.append({"provider": provider_name, "error": "circuit open"})
                fallback_used = True
                continue
            try:
                started = False
                start = time.monotonic()
                async for chunk in provider.stream(
                    messages, model, tools=tools, temperature=temperature, max_tokens=max_tokens
                ):
                    if not started:
                        started = True
                        latency_ms = (time.monotonic() - start) * 1000
                        self.health[provider_name].record(latency_ms, ok=True)
                    yield provider_name, model, chunk, fallback_used, attempts
                breaker.record_success()
                return
            except (ProviderError, httpx.TimeoutException, httpx.TransportError) as exc:
                self.health[provider_name].record(0.0, ok=False)
                breaker.record_failure()
                attempts.append({"provider": provider_name, "error": str(exc)})
                fallback_used = True
                logger.warning("streaming fallback from %s: %s", provider_name, exc)
        raise AllProvidersFailedError(attempts)


router = ModelRouter()


def parse_chaos_header(value: Optional[str]) -> set[str]:
    """Parse 'X-Tomato-Chaos: fail-provider=<name>' into {name}."""
    if not value:
        return set()
    failed: set[str] = set()
    for part in value.split(","):
        part = part.strip()
        if part.startswith("fail-provider="):
            failed.add(part.split("=", 1)[1].strip().lower())
    return failed
