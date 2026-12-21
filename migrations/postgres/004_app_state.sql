-- State that used to live only in process memory and vanished on restart.

-- Completed (and in-flight) simulator runs, as the JSON the API serves.
CREATE TABLE IF NOT EXISTS "{{schema}}".simulations (
    sim_id     TEXT PRIMARY KEY,
    status     TEXT NOT NULL,
    started_at DOUBLE PRECISION NOT NULL,
    data       TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS simulations_started ON "{{schema}}".simulations (started_at DESC);

-- Owner-paid AI report quota per IST day. Visitors are stored only as a keyed
-- hash (HMAC of the user id / IP with a server secret), never in the clear.
CREATE TABLE IF NOT EXISTS "{{schema}}".demo_quota (
    day          TEXT NOT NULL,
    visitor_hash TEXT NOT NULL,
    used         INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, visitor_hash)
);
