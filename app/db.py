"""
Shared Postgres access (production: Supabase, via its IPv4 *session* pooler).

One process-wide connection pool per database URL, with:
  * connect timeout, TCP keepalives and TLS (``sslmode=require`` for any
    non-local host unless the URL says otherwise);
  * a dedicated schema (``artha`` by default, ``ARTHA_DB_SCHEMA`` to override)
    put first on every connection's ``search_path``. Supabase exposes the
    ``public`` schema to browsers through its REST API, so ARTHA's tables live
    elsewhere and the migration revokes access from the ``anon`` and
    ``authenticated`` roles;
  * blocking checkout (waits for a free connection instead of raising);
  * dead-connection handling: a connection that errors at the network level is
    discarded, never handed out again, and ``run()`` retries the unit of work
    once on a fresh connection.

SQLite stays the default for local development and tests: everything here is
used only when ``DATABASE_URL`` is a Postgres URL.

Migrations are plain, versioned SQL files in ``migrations/postgres/``, applied
in order and recorded in ``<schema>.schema_migrations``, under an advisory lock
so two starting processes never race. (Alembic would add a dependency and an
ORM layer this code does not use; the stores issue raw SQL.)
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

logger = logging.getLogger(__name__)

T = TypeVar("T")

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations" / "postgres"
_SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", ""}

# Advisory-lock keys (64-bit). Fixed constants so every process agrees.
MIGRATION_LOCK_KEY = 0x4152_5448_4D49_4752  # "ARTHMIGR"


# ── URL handling ──────────────────────────────────────────────────────────────

def normalize_url(url: Optional[str]) -> Optional[str]:
    """Return a libpq-compatible ``postgresql://`` URL, or None if not Postgres.

    Accepts ``postgres://``, ``postgresql://`` and SQLAlchemy-style
    ``postgresql+psycopg2://``. A non-local host gets ``sslmode=require`` unless
    the URL already sets an sslmode.
    """
    if not url:
        return None
    url = url.strip()
    m = re.match(r"^(postgres|postgresql)(\+[a-z0-9_]+)?://", url)
    if not m:
        return None
    url = "postgresql://" + url[m.end():]
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    if "sslmode" not in query and (parts.hostname or "") not in _LOCAL_HOSTS:
        query["sslmode"] = "require"
    return urlunsplit(parts._replace(query=urlencode(query)))


def database_url() -> Optional[str]:
    """The configured Postgres URL (``DATABASE_URL``), normalised; None for SQLite."""
    return normalize_url(os.getenv("DATABASE_URL", ""))


def is_postgres_configured() -> bool:
    return database_url() is not None


def schema_name() -> str:
    name = os.getenv("ARTHA_DB_SCHEMA", "artha").strip().lower()
    if not _SCHEMA_RE.match(name):
        raise ValueError(f"Invalid ARTHA_DB_SCHEMA: {name!r}")
    return name


def redact(url: str) -> str:
    """URL with the password hidden, for logs."""
    return re.sub(r"(://[^:/@]+):[^@]*@", r"\1:***@", url)


# ── Pool ──────────────────────────────────────────────────────────────────────

def _is_connection_error(exc: BaseException) -> bool:
    try:
        import psycopg2
    except ImportError:  # pragma: no cover
        return False
    return isinstance(exc, (psycopg2.OperationalError, psycopg2.InterfaceError))


def _connection_class():
    from psycopg2.extensions import connection

    class ArthaConnection(connection):
        """A psycopg2 connection that records whether ARTHA's session setup ran."""

        artha_prepared = False

    return ArthaConnection


class _LazyConnectionFactory:
    """Builds the psycopg2 subclass on first use, so importing app.db needs no psycopg2."""

    _cls = None

    def __call__(self, *args, **kwargs):
        if self._cls is None:
            type(self)._cls = _connection_class()
        return self._cls(*args, **kwargs)


_ArthaConnection = _LazyConnectionFactory()


class PgPool:
    """Thread-safe pool with blocking checkout and dead-connection eviction."""

    def __init__(self, url: str, schema: str, minconn: int = 1, maxconn: int = 5,
                 checkout_timeout: float = 30.0):
        from psycopg2 import pool as pg_pool

        self.url = url
        self.schema = schema
        self.maxconn = maxconn
        self.checkout_timeout = checkout_timeout
        self._slots = threading.BoundedSemaphore(maxconn)
        self._pool = pg_pool.ThreadedConnectionPool(
            minconn, maxconn, dsn=url,
            connect_timeout=int(os.getenv("ARTHA_DB_CONNECT_TIMEOUT", "10")),
            keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=3,
            application_name="artha", connection_factory=_ArthaConnection,
        )

    def _prepare(self, conn) -> None:
        # The session pooler may not forward startup ``options``; SET persists for
        # the life of a session-mode connection, so do it once per connection.
        # The flag lives on the connection object itself. (It used to be a set of
        # id(conn): psycopg2's pool closes surplus connections on putconn, a new
        # connection can reuse the freed object's id, and it then skipped this
        # SET and queried without the schema on its search_path.)
        if getattr(conn, "artha_prepared", False):
            return
        with conn.cursor() as cur:
            cur.execute(f'SET search_path TO "{self.schema}", public')
            cur.execute("SET TIME ZONE 'UTC'")
        conn.commit()
        conn.artha_prepared = True

    def getconn(self):
        if not self._slots.acquire(timeout=self.checkout_timeout):
            raise TimeoutError(f"No database connection free after {self.checkout_timeout:.0f}s")
        try:
            conn = self._pool.getconn()
            if conn.closed:
                self._discard(conn)
                conn = self._pool.getconn()
            self._prepare(conn)
            return conn
        except BaseException:
            self._slots.release()
            raise

    def _discard(self, conn) -> None:
        try:
            self._pool.putconn(conn, close=True)
        except Exception:  # pragma: no cover - pool already closed
            pass

    def putconn(self, conn, broken: bool = False) -> None:
        try:
            if broken or conn.closed:
                self._discard(conn)
            else:
                if conn.status != 0:  # not idle: roll back anything left open
                    try:
                        conn.rollback()
                    except Exception:
                        self._discard(conn)
                        return
                self._pool.putconn(conn)
        finally:
            self._slots.release()

    @contextmanager
    def connection(self) -> Iterator[Any]:
        """A connection for one unit of work. Commits on success, rolls back on error."""
        conn = self.getconn()
        broken = False
        try:
            yield conn
            conn.commit()
        except BaseException as exc:
            broken = _is_connection_error(exc) or conn.closed != 0
            if not broken:
                try:
                    conn.rollback()
                except Exception:
                    broken = True
            raise
        finally:
            self.putconn(conn, broken=broken)

    def run(self, fn: Callable[[Any], T], retries: int = 1) -> T:
        """Run ``fn(conn)`` in a transaction, retrying once on a dropped connection.

        ``fn`` must be safe to repeat (the failed attempt is rolled back, so it is).
        """
        attempt = 0
        while True:
            try:
                with self.connection() as conn:
                    return fn(conn)
            except Exception as exc:
                if attempt < retries and _is_connection_error(exc):
                    attempt += 1
                    logger.warning("Database connection dropped (%s); retrying", type(exc).__name__)
                    time.sleep(0.2)
                    continue
                raise

    def direct_connection(self):
        """A connection outside the pool (e.g. to hold a session advisory lock)."""
        import psycopg2

        conn = psycopg2.connect(
            self.url, connect_timeout=int(os.getenv("ARTHA_DB_CONNECT_TIMEOUT", "10")),
            keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=3,
            application_name="artha-lock",
        )
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(f'SET search_path TO "{self.schema}", public')
        return conn

    def close(self) -> None:
        self._pool.closeall()


_pools: dict[tuple[str, str], PgPool] = {}
_pools_lock = threading.Lock()
_migrated: set[tuple[str, str]] = set()


def get_pool(url: Optional[str] = None, schema: Optional[str] = None) -> PgPool:
    """The process-wide pool for ``url`` (default ``DATABASE_URL``), migrations applied."""
    url = normalize_url(url) if url else database_url()
    if url is None:
        raise RuntimeError("DATABASE_URL is not a Postgres URL")
    schema = schema or schema_name()
    key = (url, schema)
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None:
            pool = PgPool(url, schema, maxconn=int(os.getenv("ARTHA_DB_POOL_MAX", "5")))
            _pools[key] = pool
            logger.info("Postgres pool ready: %s (schema %s)", redact(url), schema)
        if key not in _migrated:
            apply_migrations(pool)
            _migrated.add(key)
    return pool


def close_all() -> None:
    with _pools_lock:
        for pool in _pools.values():
            pool.close()
        _pools.clear()
        _migrated.clear()


# ── Migrations ────────────────────────────────────────────────────────────────

def _migration_files() -> list[tuple[int, str, Path]]:
    out = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        m = re.match(r"^(\d+)_([a-z0-9_]+)\.sql$", path.name)
        if not m:
            raise ValueError(f"Bad migration file name: {path.name}")
        out.append((int(m.group(1)), m.group(2), path))
    versions = [v for v, _, _ in out]
    if len(versions) != len(set(versions)):
        raise ValueError("Duplicate migration version numbers")
    return out


def apply_migrations(pool: PgPool) -> list[int]:
    """Apply pending migrations in order. Returns the versions applied now."""
    schema = pool.schema
    applied_now: list[int] = []
    conn = pool.direct_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
            try:
                cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
                cur.execute(
                    f'CREATE TABLE IF NOT EXISTS "{schema}".schema_migrations ('
                    "version INTEGER PRIMARY KEY, name TEXT NOT NULL, "
                    "applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
                )
                cur.execute(f'SELECT version FROM "{schema}".schema_migrations')
                done = {r[0] for r in cur.fetchall()}
                for version, name, path in _migration_files():
                    if version in done:
                        continue
                    sql = path.read_text().replace("{{schema}}", schema)
                    cur.execute("BEGIN")
                    try:
                        cur.execute(sql)
                        cur.execute(
                            f'INSERT INTO "{schema}".schema_migrations (version, name) VALUES (%s, %s)',
                            (version, name),
                        )
                        cur.execute("COMMIT")
                    except Exception:
                        cur.execute("ROLLBACK")
                        raise
                    applied_now.append(version)
                    logger.info("Applied migration %03d_%s to schema %s", version, name, schema)
            finally:
                cur.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_KEY,))
    finally:
        conn.close()
    return applied_now


def ping(timeout_s: float = 3.0) -> tuple[bool, Optional[str]]:
    """Cheap readiness probe: (ok, error)."""
    url = database_url()
    if url is None:
        return True, None  # SQLite mode: nothing remote to check
    try:
        pool = get_pool()

        def _q(conn):
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL statement_timeout = {int(timeout_s * 1000)}")
                cur.execute("SELECT 1")
                return cur.fetchone()[0]

        pool.run(_q)
        return True, None
    except Exception as exc:
        return False, type(exc).__name__
