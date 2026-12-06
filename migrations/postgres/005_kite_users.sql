-- Visitors' own Kite Connect apps and daily sessions. A visitor's data is only
-- ever fetched with their own API key and token; the operator's are never used
-- for anyone else. Secrets and tokens are Fernet-encrypted by the app.
CREATE TABLE IF NOT EXISTS "{{schema}}".kite_user_credentials (
    user_id         TEXT PRIMARY KEY,
    api_key         TEXT NOT NULL,
    api_secret_enc  TEXT NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS "{{schema}}".kite_user_sessions (
    user_id      TEXT PRIMARY KEY REFERENCES "{{schema}}".kite_user_credentials (user_id) ON DELETE CASCADE,
    kite_user_id TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    token_enc    TEXT NOT NULL,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Login states now say whose login they are (NULL = the operator's), so one
-- user's state can never complete another's — or the operator's — login.
ALTER TABLE "{{schema}}".kite_oauth_state ADD COLUMN IF NOT EXISTS user_id TEXT;
