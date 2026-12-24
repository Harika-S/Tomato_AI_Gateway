"""M3: per-team rate limits (RPM) and token/rupee budget tracking.

Redis is used when REDIS_URL is reachable; otherwise an in-process fallback
keeps semantics identical (used in tests and single-node dev).
"""
import asyncio
import logging
import time
from typing import Optional

from app.config import settings

logger = logging.getLogger("tomato.limits")

try:
    import redis.asyncio as aioredis
except Exception:  # pragma: no cover
    aioredis = None


class _MemoryStore:
    """Process-local fallback with the same semantics as the Redis paths."""

    def __init__(self):
        self._rpm: dict[str, int] = {}
        self._spend: dict[str, float] = {}
        self._tokens: dict[str, int] = {}
        self._rpm_window: dict[str, int] = {}

    def rpm_key(self, team_id: int) -> tuple[str, int]:
        window = int(time.time() // 60)
        key = f"rpm:{team_id}:{window}"
        if self._rpm_window.get(key) != window:
            pass  # window is embedded in the key; stale keys just age out
        return key, window

    async def incr_rpm(self, team_id: int) -> int:
        key, _ = self.rpm_key(team_id)
        # opportunistically clear keys from older windows
        self._rpm = {k: v for k, v in self._rpm.items() if k.endswith(f":{int(time.time() // 60)}")} if len(self._rpm) > 10_000 else self._rpm
        self._rpm[key] = self._rpm.get(key, 0) + 1
        return self._rpm[key]

    async def get_rpm(self, team_id: int) -> int:
        key, _ = self.rpm_key(team_id)
        return self._rpm.get(key, 0)

    async def get_spend_inr(self, team_id: int) -> float:
        return self._spend.get(f"spend:{team_id}", 0.0)

    async def add_spend_inr(self, team_id: int, amount: float) -> float:
        key = f"spend:{team_id}"
        self._spend[key] = self._spend.get(key, 0.0) + amount
        return self._spend[key]

    async def get_tokens(self, team_id: int) -> int:
        return self._tokens.get(f"tokens:{team_id}", 0)

    async def add_tokens(self, team_id: int, amount: int) -> int:
        key = f"tokens:{team_id}"
        self._tokens[key] = self._tokens.get(key, 0) + amount
        return self._tokens[key]


class _RedisStore(_MemoryStore):
    """Redis-backed counters (used whenever REDIS_URL is reachable)."""

    def __init__(self, url: str):
        super().__init__()
        self.redis = aioredis.from_url(url, decode_responses=True)

    async def incr_rpm(self, team_id: int) -> int:
        window = int(time.time() // 60)
        key = f"tomato:rpm:{team_id}:{window}"
        n = await self.redis.incr(key)
        if n == 1:
            await self.redis.expire(key, 60)
        return int(n)

    async def get_rpm(self, team_id: int) -> int:
        window = int(time.time() // 60)
        return int(await self.redis.get(f"tomato:rpm:{team_id}:{window}") or 0)

    async def get_spend_inr(self, team_id: int) -> float:
        return float(await self.redis.get(f"tomato:spend:{team_id}") or 0.0)

    async def add_spend_inr(self, team_id: int, amount: float) -> float:
        return float(await self.redis.incrbyfloat(f"tomato:spend:{team_id}", amount))

    async def get_tokens(self, team_id: int) -> int:
        return int(await self.redis.get(f"tomato:tokens:{team_id}") or 0)

    async def add_tokens(self, team_id: int, amount: int) -> int:
        return int(await self.redis.incrby(f"tomato:tokens:{team_id}", amount))


class LimitsStore:
    """Facade that picks Redis when available and silently degrades otherwise."""

    def __init__(self):
        self._store: _MemoryStore = _MemoryStore()
        self._use_redis = False

    async def _maybe_redis(self) -> None:
        if self._use_redis or not settings.redis_url or aioredis is None:
            return
        try:
            await asyncio.wait_for(self._store.redis.ping(), timeout=1.0)
            self._use_redis = True
            logger.info("rate limits/budgets using Redis")
        except Exception as exc:
            logger.warning("Redis unreachable (%s); using in-memory counters", exc)
            self._store = _MemoryStore()
            self._use_redis = True  # decision made; stays on memory backend

    async def _active(self) -> _MemoryStore:
        if not self._use_redis and settings.redis_url and aioredis is not None:
            candidate = _RedisStore(settings.redis_url)
            self._store = candidate
            await self._maybe_redis()
        return self._store

    # --- public API ---

    async def check_rpm(self, team_id: int, rpm: int) -> tuple[bool, float]:
        """Returns (allowed, seconds_until_window_reset)."""
        store = await self._active()
        count = await store.incr_rpm(team_id)
        reset_in = 60 - (time.time() % 60)
        return count <= rpm, reset_in

    async def get_spend_inr(self, team_id: int) -> float:
        store = await self._active()
        return await store.get_spend_inr(team_id)

    async def add_spend_inr(self, team_id: int, amount: float) -> float:
        store = await self._active()
        return await store.add_spend_inr(team_id, amount)

    async def get_tokens(self, team_id: int) -> int:
        store = await self._active()
        return await store.get_tokens(team_id)

    async def add_tokens(self, team_id: int, amount: int) -> int:
        store = await self._active()
        return await store.add_tokens(team_id, amount)

    async def budget_status(self, team_id: int, budget_inr: float, token_budget: int) -> dict:
        spend = await self.get_spend_inr(team_id)
        tokens = await self.get_tokens(team_id)
        return {
            "spend_inr": round(spend, 4),
            "budget_inr": budget_inr,
            "tokens_used": tokens,
            "token_budget": token_budget,
            "budget_exceeded": spend >= budget_inr,
            "token_budget_exceeded": tokens >= token_budget,
        }


limits = LimitsStore()
