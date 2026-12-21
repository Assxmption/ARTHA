"""Visitors' own Kite accounts: their key and token only, never the operator's."""

from __future__ import annotations

from datetime import datetime
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from app.data import kite

OPERATOR_KEY, OPERATOR_SECRET = "operatorKEY123", "operatorSECRET9"
USER_KEY, USER_SECRET = "visitorKEY456", "visitorSECRET7"


@pytest.fixture
def env(pg_schema, monkeypatch):
    from cryptography.fernet import Fernet

    from app.data import kite_users

    monkeypatch.setenv("KITE_SESSION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("KITE_API_KEY", OPERATOR_KEY)
    monkeypatch.setenv("KITE_API_SECRET", OPERATOR_SECRET)
    kite_users._session_cache.clear()
    kite_users._client_cache.clear()
    return kite_users


class Recorder:
    """httpx transport that records every request and answers like Kite."""

    def __init__(self):
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/session/token" and request.method == "POST":
            return httpx.Response(200, json={"status": "success", "data": {"access_token": "VISITOR-TOKEN", "user_id": "ZX9999"}})
        if request.url.path == "/quote":
            return httpx.Response(200, json={"status": "success", "data": {"NSE:TCS": {"last_price": 1.0}}})
        return httpx.Response(200, json={"status": "success", "data": {}})

    def all_text(self) -> str:
        return " ".join(str(r.url) + " " + " ".join(r.headers.values()) + " " + r.content.decode(errors="ignore")
                        for r in self.requests)


def test_full_visitor_flow_never_uses_the_operators_app(env):
    ku = env
    rec = Recorder()
    http = httpx.Client(transport=httpx.MockTransport(rec))

    ku.save_credentials("user-1", USER_KEY, USER_SECRET)
    url = ku.login_url_for("user-1")
    q = parse_qs(urlparse(url).query)
    assert q["api_key"] == [USER_KEY]
    state = parse_qs(q["redirect_params"][0])["state"][0]
    assert kite.consume_state(state) is False            # the operator's callback can't take it
    url2 = ku.login_url_for("user-1")
    state2 = parse_qs(parse_qs(urlparse(url2).query)["redirect_params"][0])["state"][0]
    assert ku.consume_user_state(state2) == "user-1"
    assert ku.consume_user_state(state2) is None          # single use

    session = ku.exchange_for_user("user-1", "REQ-TOKEN", http=http)
    assert session.user_id == "ZX9999"
    client = ku.client_for("user-1")
    client.http = http
    client.quote(["NSE:TCS"])
    assert f"token {USER_KEY}:VISITOR-TOKEN" in rec.all_text()
    with kite.caller_scope(kite.Caller("user", "user-1")):
        assert kite.get_client().api_key == USER_KEY
        assert kite.data_tier() == "user:user-1"
    ku.delete_user("user-1", http=http)
    assert ku.status_for("user-1")["configured"] is False
    text = rec.all_text()
    assert OPERATOR_KEY not in text and OPERATOR_SECRET not in text    # not once, anywhere


def test_secrets_and_tokens_are_encrypted_at_rest(env):
    from app import db

    ku = env
    ku.save_credentials("user-2", USER_KEY, USER_SECRET)
    ku.exchange_for_user("user-2", "R", http=httpx.Client(transport=httpx.MockTransport(Recorder())))

    def dump(conn):
        with conn.cursor() as cur:
            cur.execute("SELECT api_secret_enc FROM kite_user_credentials")
            a = [r[0] for r in cur.fetchall()]
            cur.execute("SELECT token_enc FROM kite_user_sessions")
            return a + [r[0] for r in cur.fetchall()]

    blob = " ".join(db.get_pool().run(dump))
    assert USER_SECRET not in blob and "VISITOR-TOKEN" not in blob


def test_users_are_isolated_from_each_other(env):
    ku = env
    ku.save_credentials("alice", USER_KEY, USER_SECRET)
    ku.exchange_for_user("alice", "R", http=httpx.Client(transport=httpx.MockTransport(Recorder())))
    with pytest.raises(kite.KiteNotConnected):
        ku.client_for("bob")
    with kite.caller_scope(kite.Caller("user", "bob")):
        assert kite.data_tier() == "public"
        with pytest.raises(kite.KiteNotConnected):
            kite.get_client()


def test_a_token_error_clears_only_that_visitors_session(env, monkeypatch):
    ku = env
    ku.save_credentials("carol", USER_KEY, USER_SECRET)
    ku.exchange_for_user("carol", "R", http=httpx.Client(transport=httpx.MockTransport(Recorder())))
    cleared_operator = []
    monkeypatch.setattr(kite, "clear_session", lambda path=None: cleared_operator.append(1))
    client = ku.client_for("carol")
    client.http = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(403, json={"status": "error", "error_type": "TokenException", "message": "expired"})))
    with pytest.raises(kite.KiteNotConnected):
        client.quote(["NSE:TCS"])
    assert not ku.has_current_session("carol") and not cleared_operator


def test_personal_kite_endpoints(env, monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app

    c = TestClient(app)
    # Local dev identity can't register a personal app (it is the operator).
    r = c.put("/api/kite/me/credentials", json={"api_key": USER_KEY, "api_secret": USER_SECRET})
    assert r.status_code == 401
