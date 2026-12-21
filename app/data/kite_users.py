"""
Visitors' own Kite Connect accounts.

A signed-in visitor can register their own Kite Connect app (API key + secret
from developers.kite.trade, with its redirect URL set to this site's
``/api/kite/user/callback``) and log in to their own Zerodha account. Their
live data is then fetched with *their* key and token only:

  * the operator's KITE_API_KEY / secret / session are never read here;
  * a visitor without a current session gets KiteNotConnected, and every caller
    falls back to the labelled delayed data;
  * secrets and tokens are Fernet-encrypted (KITE_SESSION_KEY) at rest.

Needs the Postgres database (the hosted instance). A local SQLite run has a
single user, the operator, who uses the server's own Kite connection.
"""

from __future__ import annotations

import logging
import re
import secrets
import threading
import time
from datetime import datetime
from typing import Optional
from urllib.parse import urlencode

import httpx

from app.data import kite

logger = logging.getLogger(__name__)

_KEY_RE = re.compile(r"^[A-Za-z0-9]{6,64}$")
_cache_lock = threading.Lock()
_session_cache: dict[str, tuple[float, Optional[kite.KiteSession]]] = {}
_client_cache: dict[str, kite.KiteClient] = {}
_CACHE_S = 30.0


class KiteUsersUnavailable(kite.KiteError):
    """Personal Kite connections need the Postgres database."""


def _pool():
    from app import db

    if not db.is_postgres_configured():
        raise KiteUsersUnavailable("Personal Kite connections are available on the hosted instance")
    return db.get_pool()


def available() -> bool:
    from app import db

    return db.is_postgres_configured()


def _invalidate(user_id: str) -> None:
    with _cache_lock:
        _session_cache.pop(user_id, None)
        _client_cache.pop(user_id, None)


# ── Credentials ───────────────────────────────────────────────────────────────

def save_credentials(user_id: str, api_key: str, api_secret: str) -> None:
    api_key, api_secret = api_key.strip(), api_secret.strip()
    if not (_KEY_RE.match(api_key) and _KEY_RE.match(api_secret)):
        raise kite.KiteError("That doesn't look like a Kite Connect API key and secret")
    secret_enc = kite._fernet().encrypt(api_secret.encode()).decode()

    def q(conn):
        with conn.cursor() as cur:
            cur.execute("SELECT api_key FROM kite_user_credentials WHERE user_id = %s", (user_id,))
            row = cur.fetchone()
            cur.execute(
                "INSERT INTO kite_user_credentials (user_id, api_key, api_secret_enc, updated_at) VALUES (%s, %s, %s, now()) "
                "ON CONFLICT (user_id) DO UPDATE SET api_key = excluded.api_key, "
                "api_secret_enc = excluded.api_secret_enc, updated_at = now()",
                (user_id, api_key, secret_enc),
            )
            if row and row[0] != api_key:   # a different app: the old session belongs to it
                cur.execute("DELETE FROM kite_user_sessions WHERE user_id = %s", (user_id,))

    _pool().run(q)
    _invalidate(user_id)


def _credentials(user_id: str) -> Optional[tuple[str, str]]:
    def q(conn):
        with conn.cursor() as cur:
            cur.execute("SELECT api_key, api_secret_enc FROM kite_user_credentials WHERE user_id = %s", (user_id,))
            return cur.fetchone()

    row = _pool().run(q)
    if not row:
        return None
    return row[0], kite._fernet().decrypt(row[1].encode()).decode()


def delete_user(user_id: str, http: Optional[httpx.Client] = None) -> None:
    """Forget the visitor's app and session; revoke the token at Kite (best effort)."""
    session = _load_session(user_id, use_cache=False)
    creds = None
    try:
        creds = _credentials(user_id)
    except Exception:
        pass
    if session and creds:
        try:
            (http or httpx.Client(timeout=10)).delete(
                f"{kite.API_ROOT}/session/token", headers={"X-Kite-Version": "3"},
                params={"api_key": creds[0], "access_token": session.access_token})
        except Exception:
            pass

    def q(conn):
        with conn.cursor() as cur:
            cur.execute("DELETE FROM kite_user_credentials WHERE user_id = %s", (user_id,))
            cur.execute("DELETE FROM kite_oauth_state WHERE user_id = %s", (user_id,))

    _pool().run(q)
    _invalidate(user_id)


# ── Login flow ────────────────────────────────────────────────────────────────

def login_url_for(user_id: str) -> str:
    creds = _credentials(user_id)
    if creds is None:
        raise kite.KiteError("Save your Kite Connect API key and secret first")
    state = secrets.token_urlsafe(24)
    now = time.time()

    def q(conn):
        with conn.cursor() as cur:
            cur.execute("DELETE FROM kite_oauth_state WHERE issued_at < %s", (now - kite._STATE_TTL_S,))
            cur.execute("INSERT INTO kite_oauth_state (state, issued_at, user_id) VALUES (%s, %s, %s)",
                        (state, now, user_id))

    _pool().run(q)
    params = {"v": "3", "api_key": creds[0], "redirect_params": urlencode({"state": state})}
    return f"{kite.LOGIN_URL}?{urlencode(params)}"


def consume_user_state(state: Optional[str]) -> Optional[str]:
    """Single-use: the user id this login state was issued to, or None."""
    if not state:
        return None

    def q(conn):
        with conn.cursor() as cur:
            cur.execute("DELETE FROM kite_oauth_state WHERE state = %s AND user_id IS NOT NULL "
                        "RETURNING issued_at, user_id", (state,))
            return cur.fetchone()

    row = _pool().run(q)
    if not row or time.time() - row[0] > kite._STATE_TTL_S:
        return None
    return row[1]


def exchange_for_user(user_id: str, request_token: str, http: Optional[httpx.Client] = None) -> kite.KiteSession:
    """Swap the visitor's request_token for their day's access token, with THEIR app."""
    creds = _credentials(user_id)
    if creds is None:
        raise kite.KiteError("No Kite Connect app saved for this account")
    api_key, api_secret = creds
    client = http or httpx.Client(timeout=15)
    resp = client.post(
        f"{kite.API_ROOT}/session/token", headers={"X-Kite-Version": "3"},
        data={"api_key": api_key, "request_token": request_token,
              "checksum": kite.checksum(api_key, request_token, api_secret)},
    )
    body = kite._json_or_error(resp, on_token_error=lambda: None)
    data = body.get("data") or {}
    if not data.get("access_token"):
        raise kite.KiteError("Kite session response had no access_token")
    session = kite.KiteSession(data["access_token"], str(data.get("user_id", "")), datetime.now(kite.IST).isoformat())
    token_enc = kite._fernet().encrypt(session.access_token.encode()).decode()

    def q(conn):
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO kite_user_sessions (user_id, kite_user_id, created_at, token_enc, updated_at) "
                "VALUES (%s, %s, %s, %s, now()) ON CONFLICT (user_id) DO UPDATE SET kite_user_id = excluded.kite_user_id, "
                "created_at = excluded.created_at, token_enc = excluded.token_enc, updated_at = now()",
                (user_id, session.user_id, session.created_at, token_enc),
            )

    _pool().run(q)
    _invalidate(user_id)
    return session


# ── Sessions and clients ──────────────────────────────────────────────────────

def _load_session(user_id: str, use_cache: bool = True) -> Optional[kite.KiteSession]:
    now = time.monotonic()
    if use_cache:
        with _cache_lock:
            hit = _session_cache.get(user_id)
        if hit and now - hit[0] < _CACHE_S:
            return hit[1]
    if not available():
        return None

    def q(conn):
        with conn.cursor() as cur:
            cur.execute("SELECT kite_user_id, created_at, token_enc FROM kite_user_sessions WHERE user_id = %s", (user_id,))
            return cur.fetchone()

    session = None
    try:
        row = _pool().run(q)
        if row:
            session = kite.KiteSession(kite._fernet().decrypt(row[2].encode()).decode(), row[0], row[1])
            if not session.is_current():
                session = None
    except Exception as e:
        logger.warning("Could not load a visitor's Kite session: %s", type(e).__name__)
        session = None
    with _cache_lock:
        if len(_session_cache) > 5000:
            _session_cache.clear()
        _session_cache[user_id] = (now, session)
    return session


def has_current_session(user_id: str) -> bool:
    return _load_session(user_id) is not None


def client_for(user_id: str) -> kite.KiteClient:
    """The visitor's own client. Never falls back to the operator's account."""
    session = _load_session(user_id)
    if session is None:
        raise kite.KiteNotConnected("Connect your own Kite account in Settings for live data")
    with _cache_lock:
        c = _client_cache.get(user_id)
        if c is not None and c.session.access_token == session.access_token:
            return c
    creds = _credentials(user_id)
    if creds is None:
        raise kite.KiteNotConnected("Connect your own Kite account in Settings for live data")
    c = kite.KiteClient(session, api_key=creds[0], owner=user_id)
    with _cache_lock:
        if len(_client_cache) > 500:
            _client_cache.clear()
        _client_cache[user_id] = c
    return c


def clear_user_session(user_id: str) -> None:
    def q(conn):
        with conn.cursor() as cur:
            cur.execute("DELETE FROM kite_user_sessions WHERE user_id = %s", (user_id,))

    try:
        _pool().run(q)
    finally:
        _invalidate(user_id)


def status_for(user_id: str) -> dict:
    if not available():
        return {"available": False, "configured": False, "connected": False}
    creds = _credentials(user_id)
    session = _load_session(user_id, use_cache=False)
    out = {"available": True, "configured": creds is not None, "connected": session is not None}
    if creds:
        out["api_key_hint"] = creds[0][:4] + "…" + creds[0][-2:]
    if session:
        out["kite_user_id"] = session.user_id
        out["session_created_at"] = session.created_at
    return out
