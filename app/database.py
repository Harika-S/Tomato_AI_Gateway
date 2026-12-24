"""Async SQLAlchemy engine/session factory shared by the whole app."""
import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import settings

logger = logging.getLogger("tomato.database")

engine = create_async_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def get_db():
    """FastAPI dependency yielding an AsyncSession."""
    db = SessionLocal()
    try:
        yield db
        await db.commit()
    except Exception:
        await db.rollback()
        raise
    finally:
        await db.close()


def is_postgres() -> bool:
    return engine.dialect.name == "postgresql"


async def init_db() -> None:
    """Create the pgvector extension (Postgres only) and all tables.

    On non-Postgres dialects (tests use SQLite) the pgvector-backed cache
    table is skipped and the semantic cache falls back to an in-process store.
    """
    if is_postgres():
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    else:
        from app.models import CacheEntry  # local import to avoid cycles

        tables = [t for t in Base.metadata.sorted_tables if t is not CacheEntry.__table__]
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=tables)
    logger.info("database initialized (dialect=%s)", engine.dialect.name)