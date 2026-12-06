# ARTHA data map: storage, ingestion and endpoints

*Generated from the code on 28 Nov 2026. It covers every place data comes from, where it is kept, how fresh it is, and which API endpoint serves it. File and line references are to the repo at this date.*

```
 External sources                  Ingestion (app/data, app/quant)            Stores                                   Served by
 ────────────────                  ───────────────────────────────            ──────                                   ─────────
 Zerodha Kite (read-only) ──┬──▶ kite.py · intraday.py · market_movers.py ──▶ data_cache/kite/ · data_cache/intraday/ ─▶ /api/quant/{ohlcv,quote,ticker,movers}
                            └──▶ kite_options.py · intraday_history.py                                                   /api/quant/options · /api/search
 Yahoo Finance (yfinance) ──────▶ nse.py (fallback) · live_dashboard.py ─────▶ data_cache/nse/ · data_cache/live/ ─────▶ /api/quant/{portfolio,pairs,regime}
                                  fundamentals.py · screener_cache.py · vix ─▶ screener_cache.db · india_vix_history ──▶ /api/quant/fundamentals · /api/screener/*
 NSE via jugaad-data ───────────▶ nse.py (primary daily OHLCV) ──────────────▶ data_cache/nse/{SYMBOL}.parquet
 News RSS (Google/Yahoo/ET/MC) ─▶ news.py + VADER ───────────────────────────▶ memory (10 min) · Fact Store ──────────▶ /api/news/* · /api/company/*
 MCX bhavcopy JSON ─────────────▶ mcx.py · mcx_contracts.py ─────────────────▶ data_cache/mcx/ ───────────────────────▶ /api/quant/mcx/*
 LLMs (Gemini, Groq) ───────────▶ agents/* via llm/router.py ────────────────▶ Fact Store (narratives, citations) ───▶ /api/analyze · narrative_stream
 Paper engine (internal) ───────▶ paper_book.py · intraday_paper.py ─────────▶ data_cache/paper/ledger.db ────────────▶ /api/paper/*
 Supabase (hosted) ◀── browser directly: auth, `watchlists` table, `email_has_account()` RPC
```

---

## 1. Stores

### 1.1 Databases

| Store | Engine | Written by | Read by | Contents |
|---|---|---|---|---|
| `data_cache/factstore.db` (5 MB + WAL) | SQLite; Postgres if `DATABASE_URL=postgres…` | `app/factstore/store.py` | agents, crew, `/api/analyze*`, narrative routes | **`facts`**: `fact_id` PK, `job_id`, `fact_type`, `source` (never empty), `created_at`, `data_json` (typed Pydantic payload from `app/factstore/schemas.py`).<br>**`jobs`**: `job_id`, `symbol`, `status`, `current_stage`, `stages_json`, `error`, `attempt_count` (per-stage checkpointing). |
| `data_cache/paper/ledger.db` | SQLite | `app/quant/paper_book.py` (`LEDGER_PATH`, line 61) | `/api/paper/*`, `paper_report.py` | See the table schemas below. |
| `data_cache/paper/archive/ledger_epoch1_20261127_1540.db` + `.manifest.json` | SQLite (frozen copy) | `PaperLedger.archive_and_restart` | `GET /api/paper/archive` | The epoch-1 ledger, never modified. The manifest holds its sha256, per-book P&L and git commit. |
| `data_cache/screener_cache.db` | SQLite | `app/data/screener_cache.py` (`build_screener_cache`) | `/api/screener/*` | **`screener_data`**: one row per symbol. Columns: `cached_at`, market cap, price, PE, forward PE, PB, EPS, book value, dividend yield, ROE, ROA, D/E, revenue growth, margins, FCF, beta, sector, industry, 52-week high/low.<br>194 symbols, last built 23 Sep 2026. |
| Supabase Postgres (hosted) | Postgres + RLS | the browser, using the anon key | the browser | `public.watchlists` (RLS: owner-only select/insert/update/delete; see `supabase/rls_watchlists.sql`).<br>`private.email_check_attempts` plus the security-definer RPC `email_has_account(p_email)`, rate-limited (`supabase/auth_email_check.sql`).<br>`auth.users` is managed by Supabase Auth. |

Fact types (`FactType` in `schemas.py`) and current row counts in `factstore.db`:
- `fundamental`: 7,198
- `narrative`: 40
- `report_citation`: 88
- `news_signal`: 2
- `risk_flag`: 2
- `quant_signal` and `options_signal`: defined, but not written by the live crew.

`ledger.db` tables:
- **`books`**: book, initial capital. Four books, ₹5 Cr each: `validated`, `shadow`, `intraday`, `intraday_shadow`.
- **`orders`**: the audit trail. Columns: `book`, `placed_at`, `symbol`, `side`, `quantity`, `ref_price`, `fill_price`, `cost_bps`, `notional`, `position_before`, `position_after`, `realized_pnl`, `reason`, `signal_ref`, `signal_as_of`, `price_source`, `price_observed_at`, `run_id`.
- **`marks`**: last price per symbol, with its source and time.
- **`nav`**: per book and timestamp: cash, long and short value, NAV, realised and unrealised P&L.
- **`runs`**: one row per engine cycle.
- **`targets`**: per book and symbol: weight, reason and the facts behind it.
- **`signal_snapshots`**: the last-close signal payload per date.
- **`meta`**: key/value settings, including the epoch.
- **`events`**: restatements and other notable events.

### 1.2 Files

| Path | Format | Written by | Read by | Freshness |
|---|---|---|---|---|
| `data_cache/nse/{SYMBOL}.parquet` | daily OHLCV | `app/data/nse.py` (`fetch_nse_ohlcv`): jugaad-data, then a yfinance fallback | the chart (`/api/quant/ohlcv` daily), regime, fundamentals market rows | Cached after first fetch; `force_refresh` re-pulls. MAD outlier flags are added at ingestion (rule 7). |
| `data_cache/nse/security_master.json` | JSON (git-tracked) | maintained by hand (69 names, renames and aliases, listing dates) | `symbols.py`, `market_movers.py`, `security_master.py` | Static; edit when NSE renames or lists a stock. |
| `data_cache/intraday/{SYMBOL}_5m.parquet` (70 files, 109 MB) | 5-minute bars, as traded | `app/data/intraday_history.py` via `scripts/fetch_intraday_history.py` (Kite historical API) | `intraday_research.py`, intraday validation | Incremental: only the missing tail is fetched. |
| `data_cache/intraday/corporate_actions.json` | JSON | `intraday_history.split_dates` | intraday research | Split and bonus days get masked. |
| `data_cache/kite/session.json` | JSON, mode 0600, **secret** | `kite.py` login callback | `kite.py` | Daily access token. It goes invalid at about 06:00 IST and needs a re-login. Never returned by the API. |
| `data_cache/kite/pending_states.json` | JSON | `kite.py` | `kite.py` | OAuth `state` values, 15-minute TTL (CSRF protection). |
| `data_cache/kite/instruments/{NSE,NFO}_{date}.csv` | CSV (3.6 MB) | `kite.py` | search (about 10k instruments), option chains, lot sizes | Downloaded once per day. |
| `data_cache/live/dashboard.json` | JSON | `app/quant/live_dashboard.py` (`CACHE_PATH`, line 61) | `/api/quant/{portfolio,pairs}`, the paper engine's signals | Recomputed in the background once the stored result is older than the last completed close. Contains `windows`, `universe`, `gate`, `portfolio` and `pairs` (the 2,211 → 183 → 20 → 1 funnel). |
| `data_cache/india_vix_history.parquet` | daily | `app/data/vix.py` (yfinance `^INDIAVIX`, then jugaad) | the options engine, the simulator | Cached; re-fetched when stale. |
| `data_cache/mcx/contracts.json` | JSON (git-tracked) | maintained by hand | `mcx_contracts.py`, `/api/quant/mcx/contracts` | Static. Lot and tick sizes are never guessed. |
| `data_cache/mcx/bhavcopy_{date}.parquet` | EOD rows | `app/data/mcx.py` | `/api/quant/mcx/ohlcv` | One file per trade date, fetched once. |
| `data_cache/nse_long_history_v1/*_v5.parquet` (96 files, 20 MB) | long daily history plus a manifest | `nse_long_history.py` via `scripts/fetch_nse_long_history.py` | 10-year research and validation scripts | Run by hand. |
| `data_cache/*_v5.parquet` (96) and `*_fund_v5.json` (97), at the top level | daily prices, fundamentals snapshot | older scripts (`extend_data_10yr.py`) | `historical_validation.py`, `signal_injector.py`, `run_multi_strategy_backtest.py` | Legacy research cache; not used by the live app. |
| `docs/backtest_reports/*.json` (49) | JSON, git-tracked | backtest and validation scripts, including `run_intraday_validation.py` | `/api/quant/reports*`, `/api/quant/performance`, `/api/paper/intraday` | Each run writes a new timestamped file. |
| `data/Reports/analysis_{SYM}_{id}.{md,json}` (30) and `session_replay_*.json` | Markdown and JSON | `analysis_crew.py`, `session_replay.py` | `/api/analysis-reports`, `/api/analyze/{id}`, `/api/quant/session-replay` | Written per job or replay. |
| `docs/showcase/*.pdf|xlsx` | exports | `paper_report.py` | humans | Showcase fallbacks. |

### 1.3 Orphaned or legacy (safe to review for removal; ask first)

Nothing in `app/` reads these:
- `data_cache/nifty50/` (57 files) and `data_cache/nifty100/` (91 files);
- `data_cache/paper_trades.db` (the old paper daemon, removed in Assxmption/ARTHA#9);
- `data_cache/demo_factstore.db` (written only by `scripts/generate_sample_report.py`);
- `data_cache/models/demo` (`scripts/demo_artha.py`);
- `data/Outputs/` and `data/PDFs/`, which are empty.

### 1.4 In-memory caches (lost on restart)

| Where | TTL | What |
|---|---|---|
| `intraday.py` `_QUOTE_TTL_S` | 1 s | per-symbol live quote (Kite allows about 1 request/s) |
| `intraday.py` `_TICKER_TTL_S` | 5 s | top-bar indices |
| `market_movers.py` | 5 s (Kite) / 60 s (Yahoo) | movers and breadth for the whole universe |
| `news.py` `_CACHE_TTL` | 10 min | headlines and sentiment per symbol |
| `nse_fno.py` `_CACHE_TTL` | 5 min | option chain |
| `quant_routes.py` regime | 4 h | HMM regime on NIFTY 50 |
| `quant_routes.py` `_NARRATIVE_TTL_S` | 12 h | LLM fundamentals narrative per symbol per day |
| `analysis_routes.py` `_analysis_jobs` | process lifetime | job status and progress (durable state is in `factstore.jobs`) |
| `simulator_routes.py` `_simulations` | process lifetime | **all simulator runs; lost on restart** |
| `llm/router.py` cooldowns | per 429 | provider rate-limit backoff |

### 1.5 Browser storage (per visitor)

| Key | Storage | What |
|---|---|---|
| `sb-<project>-auth-token` | localStorage | Supabase session (managed by supabase-js) |
| `artha.*` preferences | localStorage | UI preferences (`lib/preferences.js`) |
| active symbol | localStorage | last opened symbol (`lib/activeSymbol.js`) |
| recent searches | localStorage | `GlobalSearch.jsx` |
| BYOK LLM keys | sessionStorage, or localStorage only if "remember on this device" is ticked | `lib/llmKeys.js`; sent as `X-Groq-Api-Key` / `X-Gemini-Api-Key` headers |

---

## 2. Ingestion

### 2.1 By source

| Source | Module | How | Limits and quirks |
|---|---|---|---|
| **Kite Connect** (`api.kite.trade`) | `kite.py`, `intraday.py`, `market_movers.py`, `kite_options.py`, `intraday_history.py`, `symbols.py` | REST, read-only: quotes (up to 500 instruments per call), depth, historical candles, instrument dumps. **There are no order endpoints in the code** (rule 9). | Daily login: the token dies at about 06:00 IST. About 1 quote request per second. No intraday futures history and no historical option chains. |
| **Yahoo Finance** (yfinance) | `nse.py` (fallback), `live_dashboard.py`, `fundamentals.py`, `screener_cache.py`, `vix.py`, `company_routes.py`, `simulator_routes.py` | Adjusted closes (`auto_adjust=True`), statements, `.info` ratios | Delayed; always labelled as delayed in responses. Some tickers misbehave (INFY financials in USD; see memory notes). |
| **NSE via jugaad-data** | `nse.py` | Primary source for daily OHLCV | Known date-shift quirk; NSE blocks automated access intermittently. |
| **nselib / NSE website** | `nse_fno.py` | Option-chain fallback | NSE blocks bots; Kite is tried first (`kite_options.get_option_chain_kite`). |
| **News RSS** | `news.py` | Google News, Yahoo Finance, Economic Times and Moneycontrol RSS, scored by VADER | FinBERT is coded but **not installed** (`transformers` is false in `/api/health`), so live scoring is VADER-only. |
| **MCX** | `mcx.py`, `mcx_contracts.py` | Date-wise bhavcopy JSON endpoint (configurable URL) | EOD only. |
| **LLMs** | `llm/router.py` | LiteLLM tiers: cheap Gemini Flash → Groq gpt-oss-20b; mid and deep gpt-oss-120b → Gemini | Visitors can bring their own keys; otherwise the owner's demo quota applies (`DEMO_JOBS_PER_VISITOR`, `DEMO_JOBS_PER_DAY`). |

### 2.2 Background jobs (started in `app/main.py` lifespan)

| Job | Cadence | Writes |
|---|---|---|
| `paper_scheduler` (`paper_book.py`) | every 5 min in session, 30 min otherwise; file-locked | `ledger.db`: marks, NAV, runs, orders (validated and shadow books) |
| `intraday_scheduler` (`intraday_paper.py`) | 20 s after each 5-minute bar close in session; flat by 15:20; lock `data_cache/paper/intraday_scheduler.lock` | `ledger.db`: intraday books |
| `live_dashboard_cache` | lazy: recomputed in a background thread when the stored result predates the last close, or on demand via `POST /api/quant/live/refresh` | `data_cache/live/dashboard.json` |

These only run while the API process runs and the Mac is awake. Sleep freezes them, and the scheduler picks up on the next tick.

### 2.3 Manual scripts (`scripts/`)

| Script | What it fetches or computes |
|---|---|
| `fetch_intraday_history.py` | Kite 5-minute history → `data_cache/intraday/` |
| `fetch_nse_long_history.py` | long Yahoo history → `data_cache/nse_long_history_v1/` |
| `run_intraday_validation.py` | intraday walk-forward → `docs/backtest_reports/intraday_oos_*.json` |
| `run_10yr_oos_validation.py` | long out-of-sample runs → `docs/backtest_reports/` |
| `run_all_sleeve_validations.py` | sleeve validations → `docs/backtest_reports/` |
| `run_multi_strategy_backtest.py` | multi-strategy backtest → `docs/backtest_reports/` |
| `run_options_backtest.py` | options backtest → `docs/backtest_reports/` |
| `extend_data_10yr.py` | legacy top-level `*_v5` cache |
| `generate_sample_report.py`, `demo_artha.py` | demos (write `demo_factstore.db`, `models/demo`) |

---

## 3. Endpoints (63)

**Auth key:**
- **public:** no dependency.
- **user:** `get_current_user` / `require_user`.
- **optional:** `optional_user` (never returns 401).
- **admin:** `require_admin` (`ADMIN_EMAILS` / `ADMIN_USER_IDS`).

Every `/api` route sits behind the per-IP rate limiter: 600 requests/min with a burst of 40 in development, 60/min with a burst of 10 in production (`RATE_LIMIT_RPM`, `RATE_LIMIT_BURST`). Requests are capped at 1 MB.

### Market data (`app/api/quant_routes.py`, prefix `/api/quant`)
| Method | Path | Auth | Data source |
|---|---|---|---|
| GET | `/ohlcv/{symbol}?days&interval&indicators` | public | Intraday intervals: Kite, falling back to Yahoo (`intraday.py`). Daily: `data_cache/nse/` (`nse.py`). Indicators via `quant/indicators.py`. |
| GET | `/quote/{symbol}` | public | Kite quote with depth, or a delayed Yahoo snapshot (1 s cache) |
| GET | `/ticker` | public | NIFTY 50, BANKNIFTY, SENSEX, INDIA VIX (5 s cache) |
| GET | `/movers?top` | public | `market_movers.py`: one Kite batch for the security-master universe, or Yahoo daily |
| GET | `/options/{symbol}` | public | Kite option chain (IV solved locally), then the nselib fallback (5 min cache) |
| GET | `/fundamentals/{symbol}` | public | `fundamentals.get_full_fundamentals`: yfinance statements plus market rows. **No disk cache.** |
| GET | `/fundamentals/{symbol}/narrative` | optional | LLM narrative over those rows (12 h cache; writes a `narrative` fact) |
| GET | `/fundamentals/{symbol}/narrative_stream` | optional | the same, streamed as SSE |
| GET | `/regime` | public | HMM (`quant/regime.py`) on NIFTY 50 daily: Kite `NSE:NIFTY 50` when connected, else Yahoo `^NSEI` 5 years (4 h cache) |
| GET | `/portfolio` | public | `data_cache/live/dashboard.json` → portfolio panel |
| GET | `/pairs` | public | `dashboard.json` → pairs funnel and the gate |
| POST | `/live/refresh` | admin | recompute `dashboard.json` now |
| GET | `/performance` | public | `docs/backtest_reports/*.json` |
| GET | `/reports`, `/reports/latest`, `/reports/{filename}` | public | `docs/backtest_reports/` |
| GET | `/session-replay?date&refresh` | optional | `quant/session_replay.py` → `data/Reports/session_replay_*.json` |
| GET | `/mcx/contracts?commodity` | public | `data_cache/mcx/contracts.json` |
| GET | `/mcx/ohlcv/{commodity}?start_date&end_date&instrument` | public | `data_cache/mcx/bhavcopy_*.parquet` via `mcx.py` |

### Company, news, search (`company_routes.py`)
| Method | Path | Auth | Data source |
|---|---|---|---|
| GET | `/api/company/{symbol}?days` | public | yfinance `.info` and history, plus news and sentiment |
| GET | `/api/company/{symbol}/quick` | public | yfinance snapshot |
| GET | `/api/watchlist?symbols=A,B` | public | yfinance batch snapshot (the saved lists themselves live in Supabase) |
| GET | `/api/news/{symbol}?limit` | public | RSS → VADER (10 min cache) |
| GET | `/api/news/{symbol}/summary` | public | aggregated sentiment |
| GET | `/api/search?q&limit` | public | security master plus the Kite NSE instrument dump; Yahoo as a last resort |

### AI analysis (`analysis_routes.py`)
| Method | Path | Auth | Data source |
|---|---|---|---|
| POST | `/api/analyze` `{symbol, skip_llm}` | user | starts the crew job: Fact Store and LLM tiers; BYOK headers or the demo quota |
| GET | `/api/analyze/{job_id}` | public | memory, falling back to `factstore.jobs` and `data/Reports/` |
| GET | `/api/analyze/{job_id}/stream` | public | SSE progress (memory) |
| GET | `/api/analysis-reports` | public | lists `data/Reports/` |

### Paper trading (`paper_routes.py`, prefix `/api/paper`)
| Method | Path | Auth | Data source |
|---|---|---|---|
| GET | `/status` | public | scheduler state plus the last run |
| GET | `/report` | public | `ledger.db` → `paper_report.build_report` (books, orders, NAV, before- and after-cost P&L, epoch) |
| GET | `/books` | public | `ledger.db` books |
| GET | `/export/{fmt}?table` | optional | CSV, XLSX or PDF built from `ledger.db` |
| GET | `/intraday` | public | intraday engine state; admission from the latest `intraday_oos_*.json` |
| GET | `/archive` | public | `data_cache/paper/archive/*.manifest.json` |
| POST | `/run` | admin | one daily-engine cycle now |
| POST | `/intraday/run` | admin | one intraday cycle now |
| POST | `/restate` | admin | archive the epoch (sha256 manifest) and restart all books |

### Screener (`screener_routes.py`, prefix `/api/screener`)
| Method | Path | Auth | Data source |
|---|---|---|---|
| POST | `/query` | public | filters over `screener_cache.db` |
| GET | `/metrics`, `/sectors`, `/presets`, `/info` | public | `screener_cache.db` metadata |
| POST | `/refresh` | admin | re-fetch stale rows (older than 24 h) from yfinance `.info` |
| POST | `/build` | admin | full rebuild |

### Simulator (`simulator_routes.py`, prefix `/api/sim`)
| Method | Path | Auth | Data source |
|---|---|---|---|
| POST | `/start` | user | yfinance download → regime, signals, backtest; results kept in **memory only** |
| GET | `/list`, `/{id}/status`, `/{id}/trades?limit&offset`, `/{id}/positions`, `/{id}/equity?sample`, `/{id}/signals` | public | in-memory `_simulations` |

### Broker (`kite_routes.py`, prefix `/api/kite`)
| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/status` | optional | connected yes/no, user name; never the token |
| GET | `/login` | admin | redirects to the Kite login page |
| POST | `/login-url` | admin | returns the login URL with an OAuth `state` |
| GET | `/callback?request_token&status&state` | public, state-checked | exchanges the token and writes `session.json` |
| POST | `/logout` | admin | deletes the session |

### System (`system_routes.py`, `main.py`)
| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/api/health` | public | liveness, Fact Store backend, optional dependencies |
| GET | `/api/system/status` | optional | data and LLM provider status |
| GET | `/api/system/llm-policy` | optional | BYOK versus demo quota |
| POST | `/api/system/llm-key-check` | optional | validates the visitor's own keys |
| GET | `/`, `/{full_path}` | public | serves the built SPA from `frontend/dist` |

### Not served by FastAPI (browser → Supabase directly)
- Auth: sign-up, password, email OTP and reset, via Supabase Auth with Brevo SMTP.
- `watchlists`: CRUD through supabase-js, protected by RLS.
- `rpc('email_has_account')`: the rate-limited "no account with that email" check.

---

## 4. Watch-outs

1. **Admin endpoints are open on a local dev run.**
   - With `AUTH_REQUIRED=false` (the current `.env`) and a non-production `APP_ENV`, unauthenticated requests get the dev identity, and `is_admin()` returns true for it (`app/security/auth.py`).
   - So anyone who can reach port 8000 can call `/api/paper/restate`, `/api/paper/run` or `/api/kite/login`.
   - This is fine on localhost only. Any deployment must set `AUTH_REQUIRED=true` and `APP_ENV=production` (`check_production_config` enforces this at start).
2. **Read endpoints are public.** The frontend hides pages behind a Supabase login, but the API itself serves market, paper and report data to anyone (subject to the rate limit).
3. **Fundamentals have no disk cache.** Every `/api/quant/fundamentals/{symbol}` call re-fetches yfinance statements. AGENTS.md asks for a caching layer on external sources.
4. **Simulator results live in memory** and vanish on restart.
5. **The regime changes with the data source.**
   - `/api/quant/regime` fits the HMM on Kite NIFTY history when Kite is connected and on Yahoo `^NSEI` when it isn't. That's why the home page said "10 sessions" on Friday (Kite) and "27 sessions" on Saturday (Yahoo).
   - Separately, the chart uses `data_cache/nse/` (jugaad first), while the live engine uses Yahoo adjusted closes in `dashboard.json`.
6. **Legacy caches** (§1.3) take about 25 MB and confuse readers.

*Simulated trading only. Not investment advice.*
