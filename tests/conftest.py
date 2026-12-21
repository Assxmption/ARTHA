"""
Shared test configuration.

Offline tests must be deterministic and must never reach a broker: Kite is
disabled for every test unless the live suite is explicitly enabled
(ARTHA_LIVE=1, see tests/live/conftest.py).
"""

from __future__ import annotations

import os

import pytest

_LIVE = os.getenv("ARTHA_LIVE", "").lower() in ("1", "true", "yes")
# The paper-trading scheduler must never start (and write the real ledger) under tests.
os.environ["PAPER_TRADING_ENABLED"] = "false"

# Postgres-backed tests run only when asked for (CI's Postgres job, or locally
# against a throwaway container): ARTHA_TEST_PG=1 plus ARTHA_TEST_PG_URL (or
# DATABASE_URL). Every such test gets its own schema, dropped afterwards.
_PG = os.getenv("ARTHA_TEST_PG", "").lower() in ("1", "true", "yes")
_PG_URL = os.getenv("ARTHA_TEST_PG_URL") or os.getenv("DATABASE_URL", "")


@pytest.fixture(autouse=True)
def _sqlite_unless_asked(monkeypatch):
    """Ordinary tests always use SQLite, even when the CI job exports DATABASE_URL."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("ARTHA_DB_SCHEMA", raising=False)


@pytest.fixture
def pg_schema(monkeypatch):
    """(url, schema) for a fresh, empty Postgres schema; dropped after the test."""
    if not _PG:
        pytest.skip("Postgres tests need ARTHA_TEST_PG=1 and ARTHA_TEST_PG_URL/DATABASE_URL")
    import uuid

    import psycopg2

    from app import db

    url = db.normalize_url(_PG_URL)
    if url is None:
        pytest.skip("ARTHA_TEST_PG_URL / DATABASE_URL is not a Postgres URL")
    schema = f"artha_t_{uuid.uuid4().hex[:12]}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ARTHA_DB_SCHEMA", schema)
    yield url, schema
    db.close_all()
    conn = psycopg2.connect(url)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    conn.close()


@pytest.fixture(autouse=True)
def _no_kite_in_offline_tests(request, monkeypatch, tmp_path):
    if _LIVE and "live" in request.keywords:
        return
    for var in ("KITE_API_KEY", "KITE_API_SECRET", "KITE_ACCESS_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    try:
        import app.data.kite as kite
    except ImportError:
        return
    monkeypatch.setattr(kite, "SESSION_FILE", tmp_path / "kite_session.json")
    monkeypatch.setattr(kite, "_client", None)


@pytest.fixture(params=["sqlite", "postgres"])
def ledger_backend(request, monkeypatch):
    """Run a ledger test module on both backends.

    On "postgres", every distinct ledger path a test opens maps to its own fresh
    schema (so ``PaperLedger(tmp/"a.db")`` and ``PaperLedger(tmp/"b.db")`` stay
    independent, as on SQLite); all are dropped afterwards.
    """
    if request.param == "sqlite":
        yield "sqlite"
        return
    url, base = request.getfixturevalue("pg_schema")
    from app.quant import paper_book as pb

    schemas: dict[str, str] = {}
    orig_init = pb.PaperLedger.__init__

    def init(self, path=None, db_url=None):
        key = str(path)
        schema = schemas.setdefault(key, f"{base}_{len(schemas)}")
        monkeypatch.setenv("ARTHA_DB_SCHEMA", schema)
        orig_init(self, None, db_url=url)

    monkeypatch.setattr(pb.PaperLedger, "__init__", init)
    yield "postgres"
    import psycopg2

    from app import db

    db.close_all()
    conn = psycopg2.connect(url)
    conn.autocommit = True
    with conn.cursor() as cur:
        for schema in schemas.values():
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    conn.close()


@pytest.fixture(autouse=True)
def _isolated_fundamentals_cache(monkeypatch, tmp_path):
    """Each test gets its own fundamentals disk cache (never the repo's data_cache)."""
    from app.data import fundamentals

    monkeypatch.setattr(fundamentals, "_FUNDAMENTALS_CACHE_DIR", tmp_path / "fundamentals_cache")
