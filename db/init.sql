-- Runs once on first start of the postgres container.
-- pgvector is required for the semantic cache.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Application tables are created automatically by SQLAlchemy
-- (app.database.init_db) on gateway startup; nothing else is needed here.