"""Regression: the fundamentals narrative stream must not break its ContextVars.

The route used to enter ``use_keys`` inside a sync generator. Starlette runs
each ``next()`` of that generator in a fresh copy of the request context, so
the ContextVar reset at the end of the stream ran in a different Context and
raised ``ValueError: <Token ...> was created in a different Context``.
These tests stream end-to-end with a stubbed LLM and also check that the
visitor's BYOK keys and the request's Kite caller are both visible inside
the narrative work.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

GROQ = "gsk_" + "A1b2C3d4E5" * 3


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    import app.agents.fundamentals_agent as fa
    import app.api.quant_routes as qr
    import app.data.fundamentals as fund
    import app.security.auth as auth
    from app.data import kite
    from app.llm import keys as k
    from app.main import app

    seen: dict = {}

    def fake_rows(symbol):
        return [SimpleNamespace(job_id=None, symbol=symbol)]

    def fake_stream(symbol, job_id, store, rows):
        seen["keys"] = k.current_keys()
        seen["caller"] = kite.current_caller()
        yield "Revenue rose. "
        seen["keys_mid"] = k.current_keys()
        yield "Margins held."

    class FakeStore:
        def put_facts(self, rows):
            seen["stored"] = len(rows)

    monkeypatch.setattr(fund, "get_full_fundamentals", fake_rows)
    monkeypatch.setattr(fa, "stream_fundamentals_narrative", fake_stream)
    monkeypatch.setattr(qr, "_shared_fact_store", lambda: FakeStore())
    monkeypatch.setattr(auth, "resolve_kite_caller", lambda authz: ("user", "visitor-7"))
    monkeypatch.setattr(qr, "_narrative_cache", {})
    monkeypatch.setenv("LLM_OWNER_KEYS", "off")     # BYOK is the only way in
    return TestClient(app), seen


@pytest.mark.parametrize("path", ["narrative_stream", "narrative"])
def test_stream_completes_without_context_error(client, path):
    c, seen = client
    from app.llm import keys as k

    r = c.get(f"/api/quant/fundamentals/TCS/{path}", headers={"X-Groq-Api-Key": GROQ})
    assert r.status_code == 200
    assert r.headers["x-narrative-cache"] == "miss"
    assert r.text.endswith("Revenue rose. Margins held.")
    assert "*Error generating narrative.*" not in r.text
    # BYOK keys apply throughout the work, and only there.
    assert seen["keys"].groq == GROQ and seen["keys_mid"].groq == GROQ
    assert k.current_keys() is None
    # The middleware's Kite caller reaches the narrative work.
    assert seen["caller"].kind == "user" and seen["caller"].user_id == "visitor-7"
    assert seen["stored"] == 1


def test_second_request_is_served_from_cache(client):
    c, seen = client
    first = c.get("/api/quant/fundamentals/INFY/narrative_stream", headers={"X-Groq-Api-Key": GROQ})
    assert first.status_code == 200
    seen.clear()
    again = c.get("/api/quant/fundamentals/INFY/narrative_stream")
    assert again.headers["x-narrative-cache"] == "hit"
    assert again.text == "Revenue rose. Margins held."
    assert "keys" not in seen       # no LLM work on a cache hit


def test_llm_failure_mid_stream_reports_error_and_skips_cache(client, monkeypatch):
    c, _ = client
    import app.agents.fundamentals_agent as fa
    import app.api.quant_routes as qr

    def broken(symbol, job_id, store, rows):
        yield "partial "
        raise RuntimeError("provider down")

    monkeypatch.setattr(fa, "stream_fundamentals_narrative", broken)
    r = c.get("/api/quant/fundamentals/SBIN/narrative_stream", headers={"X-Groq-Api-Key": GROQ})
    assert r.status_code == 200
    assert r.text.endswith("partial \n\n*Error generating narrative.*")
    assert qr._narrative_key("SBIN") not in qr._narrative_cache
