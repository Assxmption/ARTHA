"""
Single-owner locks for background jobs that write the paper ledger.

Exactly one process may run the daily engine (and one the intraday engine) at a
time, whether that is a scheduler tick or an operator's manual "run now":

  * Postgres (production): a session-level advisory lock, held on a dedicated
    connection for as long as this process owns the job. If that connection
    drops, the server releases the lock, ``held()`` notices, and the job stops
    until it can re-acquire. Works across containers and hosts.
  * SQLite (local): an ``fcntl`` lock file next to the ledger, as before. Only
    coordinates processes on one host, which is all a SQLite file supports.

``ownership()`` is what callers use: it reuses the lock if this process already
holds it, otherwise takes it just for the duration, and raises ``NotLeader``
when another process owns the job.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

logger = logging.getLogger(__name__)


class NotLeader(RuntimeError):
    """Another process owns this job right now."""


def lock_key(name: str) -> int:
    """Stable signed 64-bit advisory-lock key for a job name."""
    return int.from_bytes(hashlib.sha256(f"artha.leader.{name}".encode()).digest()[:8], "big", signed=True)


class LeaderLock:
    def __init__(self, name: str, lock_path: Path):
        self.name = name
        self.lock_path = Path(lock_path)
        self._mutex = threading.RLock()
        self._pg_conn = None
        self._fh = None

    # -- backend selection --------------------------------------------------
    @staticmethod
    def _postgres() -> bool:
        from app import db

        return db.is_postgres_configured()

    # -- acquire / release ----------------------------------------------------
    def acquire(self) -> bool:
        """Take the lock without blocking. True if this process now holds it."""
        with self._mutex:
            if self.held():
                return True
            return self._acquire_pg() if self._postgres() else self._acquire_file()

    def _acquire_pg(self) -> bool:
        from app import db

        conn = None
        try:
            conn = db.get_pool().direct_connection()
            with conn.cursor() as cur:
                cur.execute("SELECT pg_try_advisory_lock(%s)", (lock_key(self.name),))
                ok = bool(cur.fetchone()[0])
        except Exception as exc:
            logger.warning("Leader lock %s: could not reach the database (%s)", self.name, type(exc).__name__)
            ok = False
        if ok:
            self._pg_conn = conn
        elif conn is not None:
            conn.close()
        return ok

    def _acquire_file(self) -> bool:
        import fcntl

        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_path, "a+")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        fh.seek(0)
        fh.truncate()
        fh.write(str(os.getpid()))
        fh.flush()
        self._fh = fh
        return True

    def held(self) -> bool:
        """True if this process holds the lock *right now* (checks the connection)."""
        with self._mutex:
            if self._fh is not None:
                return True
            if self._pg_conn is None:
                return False
            try:
                with self._pg_conn.cursor() as cur:
                    cur.execute("SELECT 1")
                return True
            except Exception:
                logger.warning("Leader lock %s lost: its database connection dropped", self.name)
                try:
                    self._pg_conn.close()
                except Exception:
                    pass
                self._pg_conn = None
                return False

    def release(self) -> None:
        with self._mutex:
            if self._pg_conn is not None:
                try:
                    with self._pg_conn.cursor() as cur:
                        cur.execute("SELECT pg_advisory_unlock(%s)", (lock_key(self.name),))
                except Exception:
                    pass
                try:
                    self._pg_conn.close()
                except Exception:
                    pass
                self._pg_conn = None
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    @contextmanager
    def ownership(self) -> Iterator[None]:
        """Hold the lock for a block: reuse it if held, else take it temporarily."""
        with self._mutex:
            already = self.held()
            if not already and not self.acquire():
                raise NotLeader(f"Another process is running the {self.name} engine")
        try:
            yield
        finally:
            if not already:
                self.release()

    def describe(self) -> Optional[str]:
        if self._pg_conn is not None:
            return "postgres-advisory"
        if self._fh is not None:
            return f"file:{self.lock_path}"
        return None
