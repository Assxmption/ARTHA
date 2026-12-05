#!/usr/bin/env python3
"""
Copy ARTHA's local SQLite stores into Postgres, then reconcile.

    python scripts/migrate_sqlite_to_pg.py --database-url "$DATABASE_URL"

What it copies (the local files are only read, never changed or deleted, so the
local instance keeps working exactly as before):
  * Fact Store  data_cache/factstore.db      -> <schema>.facts, <schema>.jobs
  * Ledger      data_cache/paper/ledger.db   -> <schema>.books, orders, marks, nav,
                                                runs, signal_snapshots, meta,
                                                events, targets (ids preserved)
  * Archives    data_cache/paper/archive/*.db -> <schema>.archive_* (tagged with the
                                                epoch) + epoch_manifests. Each file's
                                                sha256 must match its manifest first.

Re-running is safe: every insert skips rows already present.

Reconciliation (non-zero exit on any mismatch):
  * row counts per table, SQLite vs Postgres;
  * per book: cash, realised P&L and costs replayed from the orders on both
    sides, and NAV with the same marks;
  * archive hashes against their manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import db  # noqa: E402
from app.quant import paper_book as pb  # noqa: E402

LEDGER_TABLES = ["books", "orders", "marks", "nav", "runs", "signal_snapshots", "meta", "events", "targets"]
SERIAL_TABLES = ["orders", "runs", "events"]
EPOCH_TABLES = ["books", "orders", "nav", "runs", "targets"]


def _sqlite_rows(path: Path, table: str) -> tuple[list[str], list[tuple]]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        cur = con.execute(f"SELECT * FROM {table}")
        cols = [d[0] for d in cur.description]
        return cols, cur.fetchall()
    finally:
        con.close()


def _insert(cur, table: str, cols: list[str], rows: list[tuple], prefix: tuple = ()) -> int:
    if not rows:
        return 0
    from psycopg2.extras import execute_values

    all_cols = cols if not prefix else ["epoch", *cols]
    sql = f"INSERT INTO {table} ({', '.join(all_cols)}) VALUES %s ON CONFLICT DO NOTHING"
    execute_values(cur, sql, [prefix + tuple(r) for r in rows], page_size=500)
    return cur.rowcount


def _pg_count(pool, table: str, where: str = "", params: tuple = ()) -> int:
    def q(conn):
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {table} {where}", params)
            return cur.fetchone()[0]

    return pool.run(q)


def migrate(url: str, schema: str, factstore: Path, ledger: Path, archive_dir: Path) -> dict:
    pool = db.get_pool(url, schema=schema)
    report: dict = {"schema": schema, "copied": {}, "checks": [], "ok": True}

    def check(name: str, ok: bool, detail) -> None:
        report["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
        report["ok"] &= bool(ok)

    # ── Fact Store ────────────────────────────────────────────────────────
    if factstore.exists():
        for table in ("facts", "jobs"):
            cols, rows = _sqlite_rows(factstore, table)
            pool.run(lambda conn, t=table, c=cols, r=rows: _insert(conn.cursor(), t, c, r))
            report["copied"][table] = len(rows)
            check(f"rows:{table}", _pg_count(pool, table) >= len(rows), {"sqlite": len(rows), "postgres": _pg_count(pool, table)})

    # ── Ledger ────────────────────────────────────────────────────────────
    if ledger.exists():
        for table in LEDGER_TABLES:
            cols, rows = _sqlite_rows(ledger, table)
            pool.run(lambda conn, t=table, c=cols, r=rows: _insert(conn.cursor(), t, c, r))
            report["copied"][table] = len(rows)
            n = _pg_count(pool, table)
            check(f"rows:{table}", n == len(rows), {"sqlite": len(rows), "postgres": n})

        def fix_sequences(conn):
            with conn.cursor() as cur:
                for table in SERIAL_TABLES:
                    cur.execute(f"SELECT setval(pg_get_serial_sequence('{schema}.{table}', 'id'), "
                                f"COALESCE((SELECT MAX(id) FROM {table}), 0) + 1, false)")

        pool.run(fix_sequences)

        # Same books on both sides, replayed from the orders.
        src = pb.PaperLedger(ledger)
        dst = pb.PaperLedger(db_url=url)
        marks = src.marks()
        for book in src.books():
            sp, scash, sreal, scost = src.state(book)
            dp, dcash, dreal, dcost = dst.state(book)
            snav = scash + sum(v for k, v in pb.valuation(sp, marks).items() if k in ("long_value", "short_value"))
            dnav = dcash + sum(v for k, v in pb.valuation(dp, dst.marks()).items() if k in ("long_value", "short_value"))
            same = (abs(scash - dcash) < 1e-6 and abs(sreal - dreal) < 1e-6 and abs(scost - dcost) < 1e-6
                    and abs(snav - dnav) < 1e-6 and {s: p.quantity for s, p in sp.items()} == {s: p.quantity for s, p in dp.items()})
            check(f"book:{book}", same, {"nav": [round(snav, 2), round(dnav, 2)], "realized": [round(sreal, 2), round(dreal, 2)],
                                         "costs": [round(scost, 2), round(dcost, 2)], "positions": len(sp)})
        check("epoch", src.epoch()["epoch"] == dst.epoch()["epoch"], {"sqlite": src.epoch(), "postgres": dst.epoch()})

    # ── Archived epochs ───────────────────────────────────────────────────
    for manifest_path in sorted(archive_dir.glob("*.manifest.json")) if archive_dir.exists() else []:
        man = json.loads(manifest_path.read_text())
        file = manifest_path.with_suffix("").with_suffix(".db")
        if not file.exists():
            check(f"archive:{manifest_path.name}", False, "archive file missing")
            continue
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != man.get("sha256"):
            check(f"archive:{file.name}", False, {"manifest": man.get("sha256"), "file": digest})
            continue
        epoch = int(man["epoch"])
        if _pg_count(pool, "epoch_manifests", "WHERE epoch = %s", (epoch,)):
            check(f"archive:{file.name}", True, "already imported")
            continue
        counts = {}

        def load(conn, epoch=epoch, file=file, man=man):
            with conn.cursor() as cur:
                for table in EPOCH_TABLES:
                    cols, rows = _sqlite_rows(file, table)
                    _insert(cur, f"archive_{table}", cols, rows, prefix=(epoch,))
                    counts[table] = len(rows)
                cur.execute("INSERT INTO epoch_manifests (epoch, manifest) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                            (epoch, json.dumps(man)))

        pool.run(load)
        n_orders = _pg_count(pool, "archive_orders", "WHERE epoch = %s", (epoch,))
        expected = sum(b.get("orders", 0) for b in man.get("books", {}).values())
        check(f"archive:{file.name}", n_orders == counts["orders"] == expected,
              {"sha256": digest[:12] + "…", "orders": [expected, counts["orders"], n_orders]})
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--database-url", default=None, help="Postgres URL (default: $DATABASE_URL)")
    ap.add_argument("--schema", default=None, help="target schema (default: $ARTHA_DB_SCHEMA or 'artha')")
    ap.add_argument("--factstore", type=Path, default=ROOT / "data_cache/factstore.db")
    ap.add_argument("--ledger", type=Path, default=ROOT / "data_cache/paper/ledger.db")
    ap.add_argument("--archive-dir", type=Path, default=ROOT / "data_cache/paper/archive")
    args = ap.parse_args()
    import os

    url = db.normalize_url(args.database_url or os.getenv("DATABASE_URL", ""))
    if not url:
        print("A Postgres --database-url (or DATABASE_URL) is required", file=sys.stderr)
        return 2
    schema = args.schema or db.schema_name()
    os.environ["ARTHA_DB_SCHEMA"] = schema
    report = migrate(url, schema, args.factstore, args.ledger, args.archive_dir)
    print(json.dumps(report, indent=1, default=str))
    print(f"\n{'OK' if report['ok'] else 'MISMATCH'}: {sum(c['ok'] for c in report['checks'])}/{len(report['checks'])} checks passed"
          f" -> {db.redact(url)} schema {schema}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
