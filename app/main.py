"""FastAPI application entrypoint."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.cache.semantic_cache import semantic_cache
from app.config import settings
from app.database import init_db
from app.tracing.tracer import trace_queue

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("tomato.main")


_WEAK_ADMIN_KEYS = {"", "tomato-admin-key", "change-me-admin-key", "admin"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await trace_queue.start()
    if settings.admin_key in _WEAK_ADMIN_KEYS:
        logger.warning(
            "ADMIN_KEY is empty or a well-known default — set a strong random "
            "value before exposing admin endpoints, e.g. "
            "`python -c \"import secrets; print(secrets.token_urlsafe(32))\"`"
        )
    logger.info("Tomato AI Gateway started")
    try:
        yield
    finally:
        await trace_queue.stop()
        logger.info("Tomato AI Gateway stopped")


app = FastAPI(title="Tomato AI Gateway", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    """Health-check endpoint used by Docker and load balancers."""
    return {
        "status": "ok",
        "tracing_queue": trace_queue.size(),
        "cache_backend": semantic_cache.backend_name(),
    }


from app.control_plane import api as control_plane_api  # noqa: E402
from app.gateway import api as gateway_api  # noqa: E402

app.include_router(gateway_api.router_api)
app.include_router(control_plane_api.router)
