"""Single-owner locks for the paper engines (app/quant/leader.py), on both backends."""

from __future__ import annotations

import time

import pytest

from app.quant import paper_book as pb
from app.quant.leader import LeaderLock, NotLeader

pytestmark = pytest.mark.usefixtures("ledger_backend")


def test_only_one_owner_and_ownership_is_temporary(tmp_path):
    a = LeaderLock("t-job", tmp_path / "t.lock")
    b = LeaderLock("t-job", tmp_path / "t.lock")   # separate connection/fd = another process
    assert a.acquire() and a.held()
    assert not b.acquire()
    with pytest.raises(NotLeader):
        with b.ownership():
            pass
    a.release()
    with b.ownership():                             # takes it for the block only
        assert b.held()
        assert not a.acquire()
    assert not b.held() and a.acquire()
    a.release()


def test_manual_run_refuses_while_another_process_owns_the_ledger(tmp_path):
    other = LeaderLock("paper-daily", tmp_path / "s.lock")
    assert other.acquire()
    sched = pb.PaperScheduler(lambda: (_ for _ in ()).throw(AssertionError("must not run")),
                              lock_path=tmp_path / "s.lock")
    with pytest.raises(NotLeader):
        sched.run_now()
    other.release()


def test_run_endpoints_return_409_when_not_the_owner(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.quant import intraday_paper as ip

    monkeypatch.setattr(pb.paper_scheduler, "_leader", LeaderLock("paper-daily", tmp_path / "d.lock"))
    monkeypatch.setattr(ip.intraday_scheduler, "_leader", LeaderLock("paper-intraday", tmp_path / "i.lock"))
    holders = [LeaderLock("paper-daily", tmp_path / "d.lock"), LeaderLock("paper-intraday", tmp_path / "i.lock")]
    assert all(h.acquire() for h in holders)
    try:
        c = TestClient(app)
        assert c.post("/api/paper/run").status_code == 409
        assert c.post("/api/paper/intraday/run").status_code == 409
        r = c.post("/api/paper/restate", json={"reason": "x" * 30, "confirm": True})
        assert r.status_code == 409
    finally:
        for h in holders:
            h.release()


def test_standby_scheduler_takes_over_when_the_owner_stops(tmp_path, monkeypatch):
    owner = LeaderLock("paper-daily", tmp_path / "s.lock")
    assert owner.acquire()
    ran = []

    class Eng:
        def run_cycle(self):
            ran.append(time.time())
            return {"ok": True}

    sched = pb.PaperScheduler(lambda: Eng(), lock_path=tmp_path / "s.lock", interval_open=3600, interval_closed=3600)
    monkeypatch.setattr(pb.PaperScheduler, "STANDBY_RETRY_S", 0.2)
    sched.start()
    try:
        time.sleep(0.5)
        assert sched.state == "standby" and not ran
        owner.release()
        deadline = time.time() + 5
        while not ran and time.time() < deadline:
            time.sleep(0.05)
        assert ran and sched.state == "running"
    finally:
        sched.stop()


def test_lock_is_released_when_its_connection_dies(tmp_path, ledger_backend):
    if ledger_backend != "postgres":
        pytest.skip("Postgres session-lock behaviour")
    import psycopg2

    from app import db

    a = LeaderLock("t-conn", tmp_path / "x.lock")
    assert a.acquire()
    pid = a._pg_conn.get_backend_pid()
    killer = psycopg2.connect(db.database_url())
    killer.autocommit = True
    with killer.cursor() as cur:
        cur.execute("SELECT pg_terminate_backend(%s)", (pid,))
    killer.close()
    time.sleep(0.2)
    b = LeaderLock("t-conn", tmp_path / "x.lock")
    assert b.acquire()          # the server dropped a's lock with its session
    assert not a.held()         # and a notices instead of trading blind
    b.release()
