"""
FastAPI Application Entry Point
================================
ARTHA — Indian Markets & Commodities Intelligence System

Security: Defense-in-depth via app.security.apply_security()
  - CSP/HSTS/X-Frame-Options headers
  - Per-IP rate limiting (60 RPM default)
  - Input sanitization (XSS/SQLi rejection)
  - CORS lockdown (allowlist, no wildcards)
  - Request size limits (1 MB max)
"""

import logging
import os
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("artha")
# httpx/httpcore log every request URL at INFO; some upstream calls carry
# tokens in the query string, so those URLs must never reach host logs.
for _noisy in ("httpx", "httpcore", "urllib3", "yfinance", "LiteLLM", "litellm"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# Refuse to run a production deployment with authentication switched off.
from app.security.auth import check_production_config

_config_problems = check_production_config()
if _config_problems:
    raise RuntimeError("Unsafe production configuration: " + "; ".join(_config_problems))

# ── Ensure data directories exist ─────────────────────────────────────────────
for d in ["data/PDFs", "data/Reports", "data/Outputs", "data_cache"]:
    Path(d).mkdir(parents=True, exist_ok=True)


# ── App Lifespan ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.llm.router import ModelTier
    db_backend = "Postgres (Supabase)" if os.getenv("DATABASE_URL", "").startswith("postgres") else "SQLite (local)"

    logger.info("=" * 60)
    logger.info("  ARTHA — Indian Markets Intelligence System")
    logger.info("  [DB] %s", db_backend)
    logger.info("  [LLM] Tiered: cheap → mid → deep (see app/llm/router.py)")
    logger.info("  [SEC] Security middleware active (headers, rate-limit, CORS)")
    logger.info("  [API] http://%s:%s", os.getenv("APP_HOST", "0.0.0.0"), os.getenv("APP_PORT", "8000"))
    logger.info("=" * 60)

    # Paper books: keeps the quant engine trading *virtually* (no broker orders).
    paper_enabled = (
        os.getenv("PAPER_TRADING_ENABLED", "true").lower() == "true"
        and "PYTEST_CURRENT_TEST" not in os.environ
    )
    if paper_enabled:
        from app.quant.paper_book import paper_scheduler

        paper_scheduler.start()
        logger.info("  [PAPER] Paper-trading scheduler: %s (simulated orders only)", paper_scheduler.state)
        from app.quant.intraday_paper import intraday_scheduler

        intraday_scheduler.start()
        logger.info("  [PAPER] Intraday scheduler: %s (simulated orders only)", intraday_scheduler.state)
    yield
    if paper_enabled:
        paper_scheduler.stop()
        from app.quant.intraday_paper import intraday_scheduler

        intraday_scheduler.stop()
    logger.info("Shutting down ARTHA...")


# ── FastAPI App ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ARTHA — Indian Markets Intelligence",
    description=(
        "Production-grade Indian markets (NSE) and commodities (MCX) "
        "intelligence system. Row-level structured fundamentals analysis "
        "with a narrative AI layer, backed by a deterministic quantitative "
        "signal engine. This is not investment advice."
    ),
    version="2.0.0",
    docs_url="/docs" if os.getenv("APP_ENV", "development") == "development" else None,
    redoc_url="/redoc" if os.getenv("APP_ENV", "development") == "development" else None,
    openapi_url="/openapi.json" if os.getenv("APP_ENV", "development") == "development" else None,
    lifespan=lifespan,
)

# In the web server, code not scoped to a request's caller is treated as public,
# so nothing can reach the operator's Kite account by accident (app/data/kite.py).
from app.data import kite as _kite_mode
_kite_mode.enable_server_mode()

# ── Security Middleware ────────────────────────────────────────────────────────
# Replaces the old `allow_origins=["*"]` with defense-in-depth.
from app.security import apply_security
apply_security(app)

# ── API Routes ─────────────────────────────────────────────────────────────────
from app.api.quant_routes import quant_router
from app.api.analysis_routes import router as analysis_router
from app.api.simulator_routes import router as simulator_router
from app.api.company_routes import router as company_router
from app.api.screener_routes import router as screener_router
from app.api.kite_routes import router as kite_router
from app.api.system_routes import router as system_router
from app.api.paper_routes import router as paper_router
app.include_router(quant_router)
app.include_router(analysis_router)
app.include_router(simulator_router)
app.include_router(company_router)
app.include_router(screener_router)
app.include_router(kite_router)
app.include_router(system_router)
app.include_router(paper_router)


@app.get("/api/health", tags=["System"])
async def health_check() -> dict:
    """Return a lightweight liveness/readiness response for deployment checks."""
    optional_dependencies = {}
    for package in ("pykalman", "transformers", "torch", "psycopg2"):
        try:
            __import__(package)
            optional_dependencies[package] = True
        except ImportError:
            optional_dependencies[package] = False

    return {
        "status": "ok",
        "service": "artha",
        "factstore_backend": "postgres" if _db_is_postgres() else "sqlite",
        "frontend_build_present": (Path("frontend/dist/index.html").exists()),
        "optional_dependencies": optional_dependencies,
    }

def _db_is_postgres() -> bool:
    from app import db

    return db.is_postgres_configured()


def readiness() -> tuple[bool, dict]:
    """Is this instance actually doing its job? Database reachable, paper engine
    cycling on time (by whichever process owns it), signal engine fresh."""
    import json as _json
    from datetime import datetime as _dt, timedelta as _td

    from app import db
    from app.quant.paper_book import IST, in_session, paper_scheduler

    checks: dict = {}
    ok_db, err = db.ping()
    checks["database"] = {"ok": ok_db, "backend": "postgres" if _db_is_postgres() else "sqlite", "error": err}

    now = _dt.now(IST)
    paper_on = os.getenv("PAPER_TRADING_ENABLED", "true").lower() == "true"
    if paper_on and ok_db:
        limit_s = (2 * paper_scheduler.interval_open + 180) if in_session(now) else (2 * paper_scheduler.interval_closed + 300)
        try:
            last = paper_scheduler.engine().ledger.runs(limit=1)
            last_at = _dt.fromisoformat(last[0]["started_at"]) if last else None
        except Exception as exc:
            last_at, checks["paper_engine_error"] = None, type(exc).__name__
        age = (now - last_at).total_seconds() if last_at else None
        checks["paper_engine"] = {"ok": age is not None and age <= limit_s, "last_run_at": last_at.isoformat() if last_at else None,
                                  "age_seconds": None if age is None else int(age), "limit_seconds": limit_s,
                                  "state": paper_scheduler.state}
    try:
        from app.quant.live_dashboard import CACHE_PATH, _last_close_boundary

        computed = _json.loads(CACHE_PATH.read_text()).get("computed_at")
        computed_at = _dt.fromisoformat(computed) if computed else None
        if computed_at is not None and computed_at.tzinfo is None:
            computed_at = computed_at.replace(tzinfo=IST)
        age = (now - computed_at).total_seconds() if computed_at else None
        boundary = _last_close_boundary(now)
        # Fresh = computed after the most recent completed session close (the
        # engine's own rule), with an hour's grace for the post-close recompute.
        # A fixed age limit failed every weekend and holiday.
        fresh = computed_at is not None and computed_at >= boundary - _td(hours=24) and (
            computed_at >= boundary or (now - boundary) <= _td(hours=1))
    except (OSError, ValueError):
        computed, age, boundary, fresh = None, None, None, False
    checks["signal_engine"] = {"ok": fresh, "computed_at": computed, "age_seconds": None if age is None else int(age),
                               "last_close": boundary.isoformat() if boundary else None}
    ready = all(c.get("ok", True) for c in checks.values() if isinstance(c, dict))
    return ready, checks


@app.get("/api/health/ready", tags=["System"])
async def health_ready():
    """Readiness for uptime monitors and the deploy health gate (503 when not ready)."""
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool

    ready, checks = await run_in_threadpool(readiness)
    return JSONResponse({"ready": ready, "checks": checks}, status_code=200 if ready else 503)


# ── Static Files (Frontend) ───────────────────────────────────────────────────
frontend_dir = Path("frontend/dist")
if frontend_dir.exists():
    app.mount("/assets", StaticFiles(directory="frontend/dist/assets"), name="assets")

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        """Serve the frontend SPA."""
        return FileResponse(frontend_dir / "index.html")

    _dist_root = frontend_dir.resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        """Catch-all for SPA routing: real files inside frontend/dist, else index.html."""
        if full_path.startswith("api/"):
            # Unknown API route: a JSON 404, never the SPA shell.
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        # The path is percent-decoded by Starlette ("..%2F" → "../"), so it must be
        # resolved and contained: anything outside frontend/dist falls back to index.html.
        try:
            requested = (_dist_root / full_path).resolve()
        except (OSError, ValueError):
            requested = None
        if requested is not None and requested.is_relative_to(_dist_root) and requested.is_file():
            return FileResponse(str(requested))
        return FileResponse(str(_dist_root / "index.html"))

@app.middleware("http")
async def kite_data_scope(request: Request, call_next):
    """Kite data only through the caller's own account (licence: personal use).
    The operator uses the server's app; a visitor only their own connected app;
    everyone else gets the labelled delayed sources. The operator's account is
    never used for anyone else."""
    if not request.url.path.startswith("/api"):
        return await call_next(request)
    from starlette.concurrency import run_in_threadpool

    from app.data import kite
    from app.security.auth import resolve_kite_caller

    kind, user_id = await run_in_threadpool(resolve_kite_caller, request.headers.get("authorization"))
    with kite.caller_scope(kite.Caller(kind, user_id)):
        return await call_next(request)


@app.middleware("http")
async def add_cache_control_header(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


# ── Dev Entry Point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=os.getenv("APP_HOST", "0.0.0.0"),
        port=int(os.getenv("APP_PORT", "8000")),
        reload=os.getenv("APP_ENV", "development") == "development",
        log_level="info",
    )
