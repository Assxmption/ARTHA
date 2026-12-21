"""State that must survive restarts in production (Postgres): demo quota, simulations."""

from __future__ import annotations

import time


def test_demo_quota_survives_a_restart_and_hides_visitors(pg_schema, monkeypatch):
    from app import db
    from app.llm import keys as k

    monkeypatch.setenv("DEMO_JOBS_PER_VISITOR", "2")
    monkeypatch.setenv("DEMO_JOBS_PER_DAY", "3")
    q = k.demo_quota
    q.reset()
    assert q.consume("ip:1.2.3.4") is None and q.consume("ip:1.2.3.4") is None
    assert "free AI reports" in q.consume("ip:1.2.3.4")          # per-visitor cap
    db.close_all()                                                # restart
    assert q.remaining("ip:1.2.3.4")["visitor_remaining"] == 0    # still counted
    assert q.consume("user:abc") is None
    assert "used up" in q.consume("user:def")                     # daily cap across visitors

    def raw(conn):
        with conn.cursor() as cur:
            cur.execute("SELECT visitor_hash FROM demo_quota")
            return [r[0] for r in cur.fetchall()]

    stored = db.get_pool().run(raw)
    assert stored and not any("1.2.3.4" in h or "abc" in h for h in stored)


def test_simulation_results_survive_a_restart(pg_schema):
    from app import db
    from app.api import simulator_routes as sr

    sim_id = "sim_test0001"
    with sr._sim_lock:
        sr._simulations[sim_id] = {"sim_id": sim_id, "status": "completed", "started_at": time.time(),
                                   "final_nav": 123.0, "total_trades": 7}
    sr._persist(sim_id)
    with sr._sim_lock:
        sr._simulations.clear()                                   # restart
    db.close_all()
    assert sr._ensure_loaded(sim_id)
    assert sr._simulations[sim_id]["final_nav"] == 123.0
    # A run that was in flight when the server stopped is reported as interrupted.
    with sr._sim_lock:
        sr._simulations["sim_test0002"] = {"sim_id": "sim_test0002", "status": "running", "started_at": time.time()}
    sr._persist("sim_test0002")
    with sr._sim_lock:
        sr._simulations.clear()
    assert sr._ensure_loaded("sim_test0002")
    assert sr._simulations["sim_test0002"]["status"] == "error"
    with sr._sim_lock:
        sr._simulations.clear()
