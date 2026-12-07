-- Paper-trading ledger (app/quant/paper_book.py PaperLedger, Postgres backend).
-- Column types mirror the SQLite schema exactly: timestamps are ISO-8601 TEXT
-- and prices DOUBLE PRECISION, so rows migrate verbatim and every report,
-- export and archive hash is identical across backends.

CREATE TABLE IF NOT EXISTS "{{schema}}".books (
    book            TEXT PRIMARY KEY,
    initial_capital DOUBLE PRECISION NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS "{{schema}}".orders (
    id                BIGSERIAL PRIMARY KEY,
    book              TEXT NOT NULL,
    placed_at         TEXT NOT NULL,
    symbol            TEXT NOT NULL,
    side              TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    quantity          BIGINT NOT NULL CHECK (quantity > 0),
    ref_price         DOUBLE PRECISION NOT NULL,
    fill_price        DOUBLE PRECISION NOT NULL,
    cost_bps          DOUBLE PRECISION NOT NULL,
    notional          DOUBLE PRECISION NOT NULL,
    position_before   BIGINT NOT NULL,
    position_after    BIGINT NOT NULL,
    realized_pnl      DOUBLE PRECISION NOT NULL,
    reason            TEXT NOT NULL,
    signal_ref        TEXT NOT NULL,
    signal_as_of      TEXT,
    price_source      TEXT NOT NULL,
    price_observed_at TEXT NOT NULL,
    run_id            BIGINT
);
CREATE INDEX IF NOT EXISTS orders_book ON "{{schema}}".orders (book, id);

CREATE TABLE IF NOT EXISTS "{{schema}}".marks (
    symbol      TEXT PRIMARY KEY,
    price       DOUBLE PRECISION NOT NULL,
    observed_at TEXT NOT NULL,
    source      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS "{{schema}}".nav (
    book           TEXT NOT NULL,
    ts             TEXT NOT NULL,
    session_date   TEXT NOT NULL,
    cash           DOUBLE PRECISION NOT NULL,
    long_value     DOUBLE PRECISION NOT NULL,
    short_value    DOUBLE PRECISION NOT NULL,
    nav            DOUBLE PRECISION NOT NULL,
    realized_pnl   DOUBLE PRECISION NOT NULL,
    unrealized_pnl DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (book, ts)
);

CREATE TABLE IF NOT EXISTS "{{schema}}".runs (
    id           BIGSERIAL PRIMARY KEY,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    session_open INTEGER NOT NULL,
    traded       INTEGER NOT NULL,
    signal_as_of TEXT,
    n_orders     INTEGER NOT NULL DEFAULT 0,
    note         TEXT
);

CREATE TABLE IF NOT EXISTS "{{schema}}".signal_snapshots (
    as_of       TEXT PRIMARY KEY,
    computed_at TEXT,
    saved_at    TEXT NOT NULL,
    payload     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS "{{schema}}".meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS "{{schema}}".events (
    id      BIGSERIAL PRIMARY KEY,
    at      TEXT NOT NULL,
    kind    TEXT NOT NULL,
    epoch   INTEGER NOT NULL,
    message TEXT NOT NULL,
    ref     TEXT
);

CREATE TABLE IF NOT EXISTS "{{schema}}".targets (
    book         TEXT NOT NULL,
    symbol       TEXT NOT NULL,
    weight       DOUBLE PRECISION NOT NULL,
    reason       TEXT NOT NULL,
    signal_ref   TEXT NOT NULL,
    signal_as_of TEXT,
    facts        TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    PRIMARY KEY (book, symbol)
);

-- Closed epochs: rows are copied here unchanged, tagged with their epoch, by
-- PaperLedger.archive_and_restart. Never updated or deleted by the app.
CREATE TABLE IF NOT EXISTS "{{schema}}".archive_books   (epoch INTEGER NOT NULL, LIKE "{{schema}}".books);
CREATE TABLE IF NOT EXISTS "{{schema}}".archive_orders  (epoch INTEGER NOT NULL, LIKE "{{schema}}".orders);
CREATE TABLE IF NOT EXISTS "{{schema}}".archive_nav     (epoch INTEGER NOT NULL, LIKE "{{schema}}".nav);
CREATE TABLE IF NOT EXISTS "{{schema}}".archive_runs    (epoch INTEGER NOT NULL, LIKE "{{schema}}".runs);
CREATE TABLE IF NOT EXISTS "{{schema}}".archive_targets (epoch INTEGER NOT NULL, LIKE "{{schema}}".targets);
CREATE INDEX IF NOT EXISTS archive_orders_epoch ON "{{schema}}".archive_orders (epoch, book, id);

CREATE TABLE IF NOT EXISTS "{{schema}}".epoch_manifests (
    epoch    INTEGER PRIMARY KEY,
    manifest TEXT NOT NULL
);
