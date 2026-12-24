"""Central configuration for the Tomato AI Gateway.

All credentials come from environment variables (see .env.example).
Nothing is hardcoded except safe defaults and the public model catalog.
"""
from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- database / redis ---
    database_url: str = "postgresql+asyncpg://tomato:tomato@localhost:5432/tomato"
    dashboard_database_url: str = "postgresql+psycopg2://tomato:tomato@localhost:5432/tomato"
    redis_url: Optional[str] = "redis://localhost:6379/0"  # empty string -> in-memory fallback

    # --- providers ---
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_base_url: str = "https://api.anthropic.com"
    embedding_model: str = "text-embedding-3-small"

    # --- gateway ---
    admin_key: str = "tomato-admin-key"
    gateway_public_url: str = "http://localhost:8000"
    gateway_host: str = "0.0.0.0"
    gateway_port: int = 8000
    agent_api_key: str = ""  # optional pre-provisioned key for the refund agent

    # --- resilience ---
    provider_timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_base_seconds: float = 0.5
    circuit_failure_threshold: int = 3
    circuit_reset_seconds: float = 30.0

    # --- budgets / rate limits (defaults for new teams) ---
    default_rpm: int = 60
    default_budget_inr: float = 500.0
    default_token_budget: int = 1_000_000
    usd_to_inr: float = 85.0

    # --- semantic cache ---
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.92
    cache_ttl_seconds: int = 3600

    # --- tracing ---
    tracing_queue_size: int = 5000


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

# Public model catalog used by the router. Prices are USD per 1M tokens,
# quality is a 1-10 internal score, latency is a rolling average in ms that
# the router updates at runtime from real provider responses.
MODEL_CATALOG: dict[str, dict] = {
    "gpt-4o-mini": {
        "provider": "openai",
        "input_usd_per_mtok": 0.15,
        "output_usd_per_mtok": 0.60,
        "quality": 7.0,
        "avg_latency_ms": 900.0,
    },
    "gpt-4o": {
        "provider": "openai",
        "input_usd_per_mtok": 2.50,
        "output_usd_per_mtok": 10.00,
        "quality": 9.0,
        "avg_latency_ms": 1800.0,
    },
    "claude-3-5-haiku-latest": {
        "provider": "anthropic",
        "input_usd_per_mtok": 0.80,
        "output_usd_per_mtok": 4.00,
        "quality": 7.5,
        "avg_latency_ms": 700.0,
    },
    "claude-3-5-sonnet-latest": {
        "provider": "anthropic",
        "input_usd_per_mtok": 3.00,
        "output_usd_per_mtok": 15.00,
        "quality": 9.5,
        "avg_latency_ms": 2000.0,
    },
}


def estimate_cost_inr(model: str, input_tokens: int, output_tokens: int) -> float:
    """Cost in INR for a request, using the catalog and USD->INR rate."""
    meta = MODEL_CATALOG.get(model, {})
    usd = (
        meta.get("input_usd_per_mtok", 1.0) * input_tokens / 1_000_000
        + meta.get("output_usd_per_mtok", 2.0) * output_tokens / 1_000_000
    )
    return round(usd * settings.usd_to_inr, 6)
