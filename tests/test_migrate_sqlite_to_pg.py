"""scripts/migrate_sqlite_to_pg.py: copies everything, reconciles, and is re-runnable."""

from __future__ import annotations

import importlib.util
from datetime import timedelta
from pathlib import Path

from app.factstore.schemas import FundamentalRow
from app.factstore.store import FactStore
from tests.test_paper_book import OPEN_DAY, _engine

_spec = importlib.util.spec_from_file_location("migrate", Path("scripts/migrate_sqlite_to_pg.py"))
migrate_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(migrate_mod)


def test_migration_copies_reconciles_and_is_idempotent(tmp_path, pg_schema):
    url, schema = pg_schema
    # A SQLite ledger with real orders in epoch 2 and an archived epoch 1.
    import os

    saved = os.environ.pop("DATABASE_URL")          # build the source on SQLite
    try:
        eng, clock, feed = _engine(tmp_path)
        eng.run_cycle()
        eng.ledger.archive_and_restart("Restated for the migration test, with enough words.",
                                       OPEN_DAY + timedelta(hours=6), archive_dir=tmp_path / "archive")
        eng.run_cycle()
        fs = FactStore(db_path=str(tmp_path / "facts.db"))
        fs.put_fact(FundamentalRow(job_id="j1", symbol="TCS", fiscal_year=2026, metric="revenue",
                                   value=1.0, unit="INR_crore", source="TEST_SRC"))
        fs.upsert_job(job_id="j1", symbol="TCS", status="completed", current_stage=None, stages={}, attempt_count=1)
    finally:
        os.environ["DATABASE_URL"] = saved
    ledger_path = eng.ledger.path

    first = migrate_mod.migrate(url, schema, tmp_path / "facts.db", ledger_path, tmp_path / "archive")
    assert first["ok"], [c for c in first["checks"] if not c["ok"]]
    names = {c["check"] for c in first["checks"]}
    assert {"rows:facts", "rows:orders", "book:validated", "epoch"} <= names
    assert any(n.startswith("archive:") for n in names)
    again = migrate_mod.migrate(url, schema, tmp_path / "facts.db", ledger_path, tmp_path / "archive")
    assert again["ok"]                                # re-running is safe
    # New orders after migration continue the id sequence (no collisions).
    from app.quant import paper_book as pb

    led = pb.PaperLedger(db_url=url)
    before = max(o["id"] for o in led.orders())
    row = led.record_order(book="validated", placed_at=OPEN_DAY, symbol="TCS", side="BUY", quantity=1,
                           ref_price=100.0, cost_bps=15, reason="r", signal_ref="s", signal_as_of=None,
                           price_source="test", price_observed_at=OPEN_DAY)
    assert row["id"] == before + 1


def test_migration_refuses_an_archive_whose_hash_does_not_match(tmp_path, pg_schema):
    import json
    import sqlite3

    url, schema = pg_schema
    arch = tmp_path / "archive"
    arch.mkdir()
    db = arch / "ledger_epoch1_x.db"
    sqlite3.connect(db).close()
    (arch / "ledger_epoch1_x.manifest.json").write_text(json.dumps({"epoch": 1, "sha256": "0" * 64, "books": {}}))
    rep = migrate_mod.migrate(url, schema, tmp_path / "none.db", tmp_path / "none.db", arch)
    assert not rep["ok"]
    assert any(c["check"].startswith("archive:") and not c["ok"] for c in rep["checks"])
