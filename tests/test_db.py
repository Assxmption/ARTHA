"""Shared Postgres layer (app/db.py): URL handling, migrations, pool resilience."""

from __future__ import annotations

import threading

import pytest

from app import db


class TestNormalizeUrl:
    def test_non_postgres_is_none(self):
        assert db.normalize_url("") is None
        assert db.normalize_url("sqlite:///data_cache/factstore.db") is None

    def test_scheme_variants_are_normalised(self):
        for scheme in ("postgres", "postgresql", "postgresql+psycopg2"):
            url = db.normalize_url(f"{scheme}://u:p@localhost:5432/d")
            assert url.startswith("postgresql://u:p@localhost:5432/d")

    def test_remote_host_requires_tls_by_default(self):
        url = db.normalize_url("postgresql://u:p@aws-0-ap-south-1.pooler.supabase.com:5432/postgres")
        assert "sslmode=require" in url

    def test_explicit_sslmode_is_kept_and_local_host_is_left_alone(self):
        assert "sslmode=verify-full" in db.normalize_url("postgresql://u:p@db.example:5432/d?sslmode=verify-full")
        assert "sslmode" not in db.normalize_url("postgresql://u:p@127.0.0.1:5432/d")

    def test_redact_hides_password(self):
        assert db.redact("postgresql://user:s3cret@host/db") == "postgresql://user:***@host/db"

    def test_schema_name_is_validated(self, monkeypatch):
        monkeypatch.setenv("ARTHA_DB_SCHEMA", "artha; drop table x")
        with pytest.raises(ValueError):
            db.schema_name()


class TestMigrationsAndPool:
    def test_migrations_apply_once_and_are_recorded(self, pg_schema):
        url, schema = pg_schema
        pool = db.get_pool()
        assert db.apply_migrations(pool) == []          # already applied by get_pool

        def versions(conn):
            with conn.cursor() as cur:
                cur.execute(f'SELECT version FROM "{schema}".schema_migrations ORDER BY version')
                return [r[0] for r in cur.fetchall()]

        assert versions_ok(pool.run(versions))

    def test_browser_roles_get_no_access_to_the_schema(self, pg_schema):
        """On Supabase, anon/authenticated must not reach ARTHA's tables via REST."""
        import psycopg2

        url, schema = pg_schema
        admin = psycopg2.connect(url)
        admin.autocommit = True
        with admin.cursor() as cur:
            for role in ("anon", "authenticated"):
                cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))
                if not cur.fetchone():
                    cur.execute(f"CREATE ROLE {role} NOLOGIN")
        admin.close()
        db.get_pool()                                    # migrations run after the roles exist

        def privs(conn):
            with conn.cursor() as cur:
                cur.execute("SELECT has_schema_privilege('anon', %s, 'USAGE'), "
                            "has_schema_privilege('authenticated', %s, 'USAGE')", (schema, schema))
                return cur.fetchone()

        assert db.get_pool().run(privs) == (False, False)

    def test_run_retries_once_after_the_server_drops_the_connection(self, pg_schema):
        import psycopg2

        url, _ = pg_schema
        pool = db.get_pool()
        conn = pool.getconn()
        pid = conn.get_backend_pid()
        pool.putconn(conn)
        killer = psycopg2.connect(url)
        killer.autocommit = True
        with killer.cursor() as cur:
            cur.execute("SELECT pg_terminate_backend(%s)", (pid,))
        killer.close()

        def q(c):
            with c.cursor() as cur:
                cur.execute("SELECT 42")
                return cur.fetchone()[0]

        assert pool.run(q) == 42                         # dead connection evicted, retried

    def test_checkout_waits_for_a_free_connection(self, pg_schema, monkeypatch):
        monkeypatch.setenv("ARTHA_DB_POOL_MAX", "1")
        db.close_all()
        pool = db.get_pool()
        held = pool.getconn()
        got = []

        def worker():
            c = pool.getconn()
            got.append(c)
            pool.putconn(c)

        t = threading.Thread(target=worker)
        t.start()
        t.join(0.3)
        assert not got                                    # blocked, not an error
        pool.putconn(held)
        t.join(5)
        assert got

    def test_ping(self, pg_schema):
        assert db.ping() == (True, None)

    def test_every_checkout_has_the_schema_on_its_search_path(self, pg_schema, monkeypatch):
        # Regression (2026-12-07, production): psycopg2's pool closes connections
        # returned beyond minconn; new ones could reuse a freed connection's id()
        # and skip the search_path SET, so queries failed with "relation ... does
        # not exist". Churn connections the same way and check every checkout.
        url, schema = pg_schema
        monkeypatch.setenv("ARTHA_DB_POOL_MAX", "4")
        db.close_all()
        pool = db.get_pool()
        for _ in range(60):
            conns = [pool.getconn() for _ in range(4)]   # three beyond minconn=1
            for c in conns:
                with c.cursor() as cur:
                    cur.execute("SELECT (current_schemas(false))[1]")
                    assert cur.fetchone()[0] == schema
                    cur.execute("SELECT count(*) FROM schema_migrations")  # unqualified, like the app
                c.commit()
            for c in conns:
                pool.putconn(c)                           # surplus ones get closed here


def versions_ok(versions: list[int]) -> bool:
    files = [v for v, _, _ in db._migration_files()]
    return versions == files and versions[0] == 1
