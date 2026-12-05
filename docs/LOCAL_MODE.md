# Running ARTHA locally (full capabilities)

The local instance is a first-class way to run ARTHA, not a cut-down copy of
production. Use it for showcases that need everything at once.

## What runs locally

With `DATABASE_URL` empty in `.env` (the default), every store is a SQLite file
in `data_cache/`, and:

- **Both paper engines** run on their schedulers: the daily engine every 5 minutes
  in session and every 30 otherwise, and the intraday engine after every 5-minute
  bar. The live signal engine recomputes after each close.
- **Live Kite data** is shown everywhere. Locally you are the operator, so nothing
  is gated: quotes, movers, option chains, 5-minute bars.
- **The AI analysis crew, fundamentals narratives, simulator and exports** all work
  as before. Optional extras, such as FinBERT via `requirements-ml.txt`, can be
  installed here even though the 1 GB server can't hold them.

Start it as before:

```bash
.venv/bin/python -m uvicorn app.main:app --port 8000
```

```bash
cd frontend && npx vite
```

Then sign in, and go to Settings → Broker → Connect Kite. Keep the Mac awake during
market hours (`caffeinate -d`), because sleep pauses the engines.

## Keeping a local copy of the data

`scripts/migrate_sqlite_to_pg.py` only reads the SQLite files; it never changes
or deletes them. After the move to Postgres the local files remain a complete
copy as of the migration, and the local instance keeps working on them.

To work on production's data from your Mac instead, set `DATABASE_URL` to the
Supabase session-pooler string. Both machines can run at once: the paper engines
take a Postgres advisory lock, so only one instance trades the books, and the
other waits on standby and takes over if the first stops.

## Things to know

- **One Kite login per key.** If the local and production instances use the same
  Kite API key, logging in on one may invalidate the other's token. Check
  Zerodha's current behaviour before relying on both at once.
- **Whose Kite account serves whom (hosted site).** Kite Connect is licensed
  for personal use, so each account's data serves only its owner:
  - **the operator** (you) uses the server's Kite app (`KITE_API_KEY`);
  - **a visitor** can connect their own Kite Connect app in Settings → "Your
    Kite account", and then sees live data from their own account only;
  - **everyone else** sees the labelled delayed sources.

  The operator's key, secret and token are never used for anyone else: unscoped
  code in the server is treated as public, and caches are kept per account.
  Paper books are the operator's simulated trades, so visitors see them as of
  the last close while the market is open. Locally you are the operator, and
  none of this limits you.
