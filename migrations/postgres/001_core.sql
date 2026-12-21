-- ARTHA core schema: Fact Store (facts, jobs).
-- Applied by app/db.py:apply_migrations inside one transaction. {{schema}} is
-- replaced with the configured schema name (default "artha").

-- Supabase's REST API serves the "public" schema to browsers with the anon key.
-- ARTHA's tables live in their own schema, and the browser-facing roles get no
-- access to it at all. The roles exist only on Supabase, so check first.
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
    EXECUTE 'REVOKE ALL ON SCHEMA "{{schema}}" FROM anon';
    EXECUTE 'ALTER DEFAULT PRIVILEGES IN SCHEMA "{{schema}}" REVOKE ALL ON TABLES FROM anon';
    EXECUTE 'ALTER DEFAULT PRIVILEGES IN SCHEMA "{{schema}}" REVOKE ALL ON SEQUENCES FROM anon';
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
    EXECUTE 'REVOKE ALL ON SCHEMA "{{schema}}" FROM authenticated';
    EXECUTE 'ALTER DEFAULT PRIVILEGES IN SCHEMA "{{schema}}" REVOKE ALL ON TABLES FROM authenticated';
    EXECUTE 'ALTER DEFAULT PRIVILEGES IN SCHEMA "{{schema}}" REVOKE ALL ON SEQUENCES FROM authenticated';
  END IF;
END $$;

CREATE TABLE IF NOT EXISTS "{{schema}}".facts (
    fact_id     TEXT PRIMARY KEY,
    job_id      TEXT NOT NULL,
    fact_type   TEXT NOT NULL,
    source      TEXT NOT NULL CHECK (source <> ''),
    created_at  TIMESTAMPTZ NOT NULL,
    data_json   JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_job_id   ON "{{schema}}".facts (job_id);
CREATE INDEX IF NOT EXISTS idx_facts_job_type ON "{{schema}}".facts (job_id, fact_type);
CREATE INDEX IF NOT EXISTS idx_facts_type     ON "{{schema}}".facts (fact_type);

CREATE TABLE IF NOT EXISTS "{{schema}}".jobs (
    job_id        TEXT PRIMARY KEY,
    symbol        TEXT NOT NULL,
    status        TEXT NOT NULL,
    current_stage TEXT,
    stages_json   JSONB NOT NULL,
    error         TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 1,
    created_at    TIMESTAMPTZ NOT NULL,
    updated_at    TIMESTAMPTZ NOT NULL
);
