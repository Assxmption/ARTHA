"""/api/health/ready and the production start-up guard."""

from __future__ import annotations

import json
from datetime import datetime, timedelta


def _client():
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)


def test_ready_when_db_engine_and_signals_are_fresh(tmp_path, monkeypatch):
    from app.quant import live_dashboard, paper_book as pb

    now = datetime.now(pb.IST)
    ledger = pb.PaperLedger(tmp_path / "l.db")
    rid = ledger.start_run(now - timedelta(minutes=3), session_open=False, traded=False, signal_as_of=None)
    ledger.finish_run(rid, now, 0, "ok")
    monkeypatch.setattr(pb.paper_scheduler, "_engine", pb.PaperEngine(ledger, signals=dict, prices=lambda s: {}))
    dash = tmp_path / "dashboard.json"
    dash.write_text(json.dumps({"computed_at": (now - timedelta(hours=2)).isoformat()}))
    monkeypatch.setattr(live_dashboard, "CACHE_PATH", dash)
    monkeypatch.setenv("PAPER_TRADING_ENABLED", "true")
    r = _client().get("/api/health/ready")
    assert r.status_code == 200, r.json()
    assert r.json()["checks"]["paper_engine"]["ok"] is True


def test_not_ready_when_the_paper_engine_has_stalled(tmp_path, monkeypatch):
    from app.quant import live_dashboard, paper_book as pb

    now = datetime.now(pb.IST)
    ledger = pb.PaperLedger(tmp_path / "l.db")
    ledger.start_run(now - timedelta(hours=9), session_open=False, traded=False, signal_as_of=None)
    monkeypatch.setattr(pb.paper_scheduler, "_engine", pb.PaperEngine(ledger, signals=dict, prices=lambda s: {}))
    dash = tmp_path / "dashboard.json"
    dash.write_text(json.dumps({"computed_at": now.isoformat()}))
    monkeypatch.setattr(live_dashboard, "CACHE_PATH", dash)
    monkeypatch.setenv("PAPER_TRADING_ENABLED", "true")
    r = _client().get("/api/health/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["paper_engine"]["ok"] is False


def test_production_guard_lists_every_missing_setting(monkeypatch):
    from app.security.auth import check_production_config

    monkeypatch.setenv("APP_ENV", "production")
    for var in ("AUTH_REQUIRED", "ALLOWED_ORIGINS", "ADMIN_EMAILS", "ADMIN_USER_IDS", "TRUSTED_PROXY_HOPS",
                "KITE_SESSION_KEY", "SUPABASE_URL", "VITE_SUPABASE_URL", "SUPABASE_JWT_SECRET"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("KITE_API_KEY", "k")
    problems = " ".join(check_production_config())
    for needle in ("AUTH_REQUIRED", "ALLOWED_ORIGINS", "ADMIN_EMAILS", "DATABASE_URL", "TRUSTED_PROXY_HOPS",
                   "KITE_SESSION_KEY"):
        assert needle in problems
    monkeypatch.setenv("APP_ENV", "development")
    assert check_production_config() == []          # local runs are never blocked


def test_signal_engine_is_fresh_over_a_weekend(tmp_path, monkeypatch):
    """Sunday: the newest possible result is from Friday's close, ~40 h old. Still ready."""
    from datetime import datetime as real_dt

    import app.main as main_mod
    from app.quant import live_dashboard, paper_book as pb

    sunday = real_dt(2026, 12, 6, 10, 0, tzinfo=pb.IST)
    friday_after_close = real_dt(2026, 12, 4, 16, 45, tzinfo=pb.IST)
    dash = tmp_path / "dashboard.json"
    dash.write_text(json.dumps({"computed_at": friday_after_close.isoformat()}))
    monkeypatch.setattr(live_dashboard, "CACHE_PATH", dash)
    monkeypatch.setenv("PAPER_TRADING_ENABLED", "false")

    class _DT(real_dt):
        @classmethod
        def now(cls, tz=None):
            return sunday

    monkeypatch.setattr("datetime.datetime", _DT)
    ready, checks = main_mod.readiness()
    assert checks["signal_engine"]["ok"] is True, checks
    # A result from before Friday's close is stale.
    dash.write_text(json.dumps({"computed_at": real_dt(2026, 12, 3, 16, 45, tzinfo=pb.IST).isoformat()}))
    ready, checks = main_mod.readiness()
    assert checks["signal_engine"]["ok"] is False
