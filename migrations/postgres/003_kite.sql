-- Kite Connect login state, so a container restart neither logs the operator
-- out nor breaks a login that is mid-redirect. The access token is encrypted
-- by the app (Fernet, key in KITE_SESSION_KEY) before it reaches the database.
CREATE TABLE IF NOT EXISTS "{{schema}}".kite_session (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    user_id     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    token_enc   TEXT NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS "{{schema}}".kite_oauth_state (
    state      TEXT PRIMARY KEY,
    issued_at  DOUBLE PRECISION NOT NULL
);
