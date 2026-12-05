"""Kite data stays with the operator (licence: personal use), and the session
survives restarts when Postgres is configured (encrypted at rest)."""

from __future__ import annotations

from datetime import datetime

import pytest

from app.data import kite


class _FakeClient:
    def __init__(self):
        self.calls = 0
        self.session = kite.KiteSession("t", "u", datetime.now(kite.IST).isoformat())

    def quote(self, keys):
        self.calls += 1
        return {k: {"last_price": 100.0, "ohlc": {"close": 99.0, "open": 99.5, "high": 101, "low": 98},
                    "volume": 1, "depth": None} for k in keys}

    def instruments(self, exchange):
        return [{"exchange": exchange}]


def test_only_the_operator_gets_the_operators_client(monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr(kite, "is_configured", lambda: True)
    monkeypatch.setattr(kite, "load_session", lambda path=None: kite.KiteSession("t", "u", datetime.now(kite.IST).isoformat()))
    monkeypatch.setattr(kite, "KiteClient", lambda session: fake)
    monkeypatch.setattr(kite, "_client", None)
    with kite.operator_scope():
        assert kite.get_client() is fake
        assert kite.data_tier() == "operator"
    with kite.caller_scope(kite.PUBLIC):
        for ref in (False, True):                      # not even for reference data
            with pytest.raises(kite.KiteNotConnected):
                kite.get_client(reference=ref)
        assert kite.data_tier() == "public"
    # A signed-in visitor without their own connection: no client, never the operator's.
    monkeypatch.setattr("app.data.kite_users.client_for",
                        lambda uid: (_ for _ in ()).throw(kite.KiteNotConnected("not connected")))
    with kite.caller_scope(kite.Caller("user", "u-1")):
        with pytest.raises(kite.KiteNotConnected):
            kite.get_client()


def test_unscoped_code_in_the_web_server_is_public(monkeypatch):
    """A thread started from a request (no caller set) can't reach the operator's account."""
    monkeypatch.setattr(kite, "_server_mode", True)
    assert kite.current_caller().kind == "public"
    monkeypatch.setattr(kite, "_server_mode", False)          # scripts on the operator's machine
    assert kite.current_caller().kind == "operator"


def test_quote_cache_is_split_by_tier(monkeypatch):
    """A Kite quote fetched for the operator must not be served to the public."""
    from app.data import intraday

    fake = _FakeClient()
    monkeypatch.setattr(kite, "get_client", lambda reference=False: (_ for _ in ()).throw(kite.KiteNotConnected("x"))
                        if not kite.live_data_allowed() else fake)
    monkeypatch.setattr(kite, "kite_symbol", lambda s: ("NSE", s))
    monkeypatch.setattr(intraday, "_quote_cache", {})

    class _YF:
        def __init__(self, sym):
            class FI:
                last_price, previous_close, open, day_high, day_low, last_volume = 50.0, 49.0, 49, 51, 48, 10
            self.fast_info = FI()

    import yfinance
    monkeypatch.setattr(yfinance, "Ticker", _YF)
    with kite.operator_scope():
        op = intraday.get_quote("TCS")
    with kite.caller_scope(False):
        pub = intraday.get_quote("TCS")
    assert op["source"] != pub["source"]
    assert "kite" in op["source"].lower() and "kite" not in pub["source"].lower()


def test_api_requests_are_public_unless_from_the_operator(monkeypatch):
    from contextlib import contextmanager

    from fastapi.testclient import TestClient

    from app.main import app

    seen = []
    real_scope = kite.caller_scope

    @contextmanager
    def recording_scope(caller):
        seen.append(caller.kind)
        with real_scope(caller):
            yield

    monkeypatch.setattr(kite, "caller_scope", recording_scope)
    c = TestClient(app)
    # Local development (auth not required): the dev identity is the operator.
    c.get("/api/health")
    # Production: anonymous callers, and callers with bad tokens, are the public.
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("SUPABASE_JWT_SECRET", "x" * 40)
    c.get("/api/health")
    c.get("/api/health", headers={"Authorization": "Bearer not-a-valid-token"})
    assert seen == ["operator", "public", "public"]


def test_session_and_oauth_state_live_in_postgres_encrypted(pg_schema, monkeypatch):
    from cryptography.fernet import Fernet

    from app import db

    monkeypatch.setenv("KITE_SESSION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("KITE_API_KEY", "k")
    monkeypatch.setenv("KITE_API_SECRET", "s")
    monkeypatch.setattr(kite, "_db_cache", {"at": 0.0, "session": None})
    now = datetime.now(kite.IST).isoformat()
    kite.save_session(kite.KiteSession("secret-token", "AB1234", now))

    def raw(conn):
        with conn.cursor() as cur:
            cur.execute("SELECT token_enc FROM kite_session WHERE id = 1")
            return cur.fetchone()[0]

    assert "secret-token" not in db.get_pool().run(raw)       # encrypted at rest
    db.close_all()                                            # "restart"
    monkeypatch.setattr(kite, "_db_cache", {"at": 0.0, "session": None})
    got = kite.load_session()
    assert got.access_token == "secret-token" and got.user_id == "AB1234"

    url, state = kite.login_url()
    assert kite.consume_state(state) is True
    assert kite.consume_state(state) is False                 # single use
    kite.clear_session()
    monkeypatch.setattr(kite, "_db_cache", {"at": 0.0, "session": None})
    assert kite.load_session() is None


def test_postgres_mode_refuses_to_store_the_token_without_a_key(pg_schema, monkeypatch):
    monkeypatch.delenv("KITE_SESSION_KEY", raising=False)
    with pytest.raises(kite.KiteError):
        kite.save_session(kite.KiteSession("t", "u", datetime.now(kite.IST).isoformat()))


def test_public_sees_paper_books_as_of_the_last_close_during_the_session(tmp_path, monkeypatch):
    from app.api import paper_routes as pr_routes
    from app.quant import paper_book as pb

    live = {"notes": [], "books": [{"orders": [{"price_source": "kite-ltp", "placed_at": "2026-12-07T10:00:00+05:30"}],
                                    "positions": [{"symbol": "TCS", "last_price": 3010.0}]}], "tag": "live"}
    monkeypatch.setattr(pr_routes, "_report", lambda: __import__("copy").deepcopy(live))
    monkeypatch.setattr(pr_routes, "_PUBLIC_SNAPSHOT", tmp_path / "public_report.json")
    open_now = {"v": False}
    monkeypatch.setattr(pb, "in_session", lambda now: open_now["v"])

    # After the close, the public gets the current report, and it becomes the snapshot.
    with kite.caller_scope(False):
        assert pr_routes._report_for_caller()["tag"] == "live"
    live["tag"] = "intraday-update"
    open_now["v"] = True
    with kite.caller_scope(False):
        pub = pr_routes._report_for_caller()
    assert pub["tag"] == "live" and pub["public_delayed"] is True     # frozen at the close
    assert any("licensed" in n for n in pub["notes"])
    with kite.operator_scope():
        assert pr_routes._report_for_caller()["tag"] == "intraday-update"   # operator: live

    # No snapshot yet: today's Kite-priced rows are withheld rather than shown.
    (tmp_path / "public_report.json").unlink()
    monkeypatch.setattr(pr_routes, "datetime", type("D", (), {"now": staticmethod(
        lambda tz=None: __import__("datetime").datetime(2026, 12, 7, 11, 0, tzinfo=tz))}))
    with kite.caller_scope(False):
        pub = pr_routes._report_for_caller()
    assert pub["books"][0]["orders"] == [] and pub["books"][0]["positions"] == []


def test_daily_bar_cache_is_separate_per_account(tmp_path, monkeypatch):
    from app.data import nse

    monkeypatch.setattr(nse, "_DEFAULT_CACHE_DIR", tmp_path)
    with kite.operator_scope():
        assert nse._tier_cache_dir() == tmp_path
    with kite.caller_scope(kite.PUBLIC):
        assert nse._tier_cache_dir() == tmp_path / "public"
    monkeypatch.setattr("app.data.kite_users.has_current_session", lambda uid: True)
    with kite.caller_scope(kite.Caller("user", "u-9")):
        d = nse._tier_cache_dir()
        assert d.parent == tmp_path / "users" and "u-9" not in str(d)
