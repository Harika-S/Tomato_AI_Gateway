"""M4: embedding-based semantic cache.

- pgvector backend on PostgreSQL (cosine distance `<=>`).
- In-process backend elsewhere (tests / dev without pgvector).
- Team-isolated, model-aware and prompt-version-aware.
- Configurable similarity threshold and TTL; hit/miss metrics.
"""
import logging
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import delete, select

from app.config import settings
from app.database import SessionLocal, is_postgres
from app.models import CacheEntry

logger = logging.getLogger("tomato.cache")


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


async def _embed(text: str) -> list[float]:
    """Real embedding call via the OpenAI provider (monkeypatched in tests)."""
    from app.providers.openai_provider import OpenAIProvider

    return await OpenAIProvider().embed(text)


class _MemoryBackend:
    """In-process store with identical semantics (tests, non-PG deployments)."""

    backend_name = "memory"

    def __init__(self):
        self.entries: list[dict] = []

    async def lookup(self, emb, team_id, model, prompt_version, threshold, ttl):
        now = time.time()
        best, best_sim = None, -1.0
        for e in self.entries:
            if (e["team_id"], e["model"], e["prompt_version"]) != (team_id, model, prompt_version):
                continue
            if now - e["ts"] > ttl:
                continue
            sim = _cosine_sim(emb, e["embedding"])
            if sim >= threshold and sim > best_sim:
                best, best_sim = e, sim
        return dict(best["response"]) if best else None

    async def store(self, emb, team_id, model, prompt_version, response):
        self.entries.append({
            "team_id": team_id, "model": model, "prompt_version": prompt_version,
            "embedding": emb, "response": response, "ts": time.time(),
        })

    async def clear(self, team_id: Optional[int] = None):
        if team_id is None:
            self.entries = []
        else:
            self.entries = [e for e in self.entries if e["team_id"] != team_id]


class _PgVectorBackend:
    backend_name = "pgvector"

    async def lookup(self, emb, team_id, model, prompt_version, threshold, ttl):
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=ttl)
        async with SessionLocal() as db:
            stmt = (
                select(CacheEntry)
                .where(
                    CacheEntry.team_id == team_id,
                    CacheEntry.model == model,
                    CacheEntry.prompt_version == prompt_version,
                    CacheEntry.created_at >= cutoff,
                )
                .order_by(CacheEntry.embedding.cosine_distance(emb))
                .limit(10)
            )
            rows = (await db.execute(stmt)).scalars().all()
            for row in rows:
                if row.embedding is None:
                    continue
                sim = _cosine_sim(emb, list(row.embedding))
                # rows are ordered by cosine distance (best first), and
                # similarity = 1 - cosine_distance, so compare the similarity
                # against the threshold exactly like the memory backend does
                if sim >= threshold:
                    return dict(row.response)
            return None

    async def store(self, emb, team_id, model, prompt_version, response):
        async with SessionLocal() as db:
            db.add(CacheEntry(
                team_id=team_id, model=model, prompt_version=prompt_version,
                embedding=emb, response=response,
            ))
            await db.commit()

    async def clear(self, team_id: Optional[int] = None):
        async with SessionLocal() as db:
            stmt = delete(CacheEntry)
            if team_id is not None:
                stmt = stmt.where(CacheEntry.team_id == team_id)
            await db.execute(stmt)
            await db.commit()


class SemanticCache:
    def __init__(self):
        self.threshold = settings.cache_similarity_threshold
        self.ttl = settings.cache_ttl_seconds
        self.hits = 0
        self.misses = 0
        self._backend = _PgVectorBackend() if is_postgres() else _MemoryBackend()

    def backend_name(self) -> str:
        return self._backend.backend_name

    @property
    def enabled(self) -> bool:
        return settings.cache_enabled and bool(settings.openai_api_key)

    @staticmethod
    def _cache_text(messages: list[dict]) -> str:
        """Cache key text: concatenation of message contents."""
        return "\n".join(
            f"{m.get('role')}:{m.get('content') or ''}" for m in messages
        )

    async def lookup(self, team_id: int, model: str, prompt_version: str, messages: list[dict]):
        if not self.enabled:
            return None
        try:
            emb = await _embed(self._cache_text(messages))
            hit = await self._backend.lookup(
                emb, team_id, model, prompt_version, self.threshold, self.ttl
            )
        except Exception as exc:  # cache must never break requests
            logger.warning("cache lookup failed: %s", exc)
            return None
        if hit is not None:
            self.hits += 1
        else:
            self.misses += 1
        return hit

    async def store(self, team_id: int, model: str, prompt_version: str, messages: list[dict], response: dict):
        if not self.enabled:
            return
        try:
            emb = await _embed(self._cache_text(messages))
            await self._backend.store(emb, team_id, model, prompt_version, response)
        except Exception as exc:
            logger.warning("cache store failed: %s", exc)

    async def clear(self, team_id: Optional[int] = None):
        await self._backend.clear(team_id)

    def metrics(self) -> dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "backend": self._backend.backend_name,
        }


semantic_cache = SemanticCache()
