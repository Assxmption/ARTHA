"""Per-symbol, per-day disk cache for get_full_fundamentals (app/data/fundamentals.py)."""
from __future__ import annotations

import json
from datetime import date

import pytest

from app.data import fundamentals as fund
from app.factstore.schemas import FundamentalRow


def _rows(symbol="TCS"):
    return [
        FundamentalRow(job_id="pending", symbol=symbol, fiscal_year=2024, metric="revenue",
                       value=240893.0, unit="INR_crore", source=f"YFINANCE_{symbol}_FY2024"),
        FundamentalRow(job_id="pending", symbol=symbol, fiscal_year=2025, metric="eps",
                       value=None, unit="INR", source=f"YFINANCE_{symbol}_FY2025"),
        FundamentalRow(job_id="pending", symbol=symbol, fiscal_year=2025, metric="annual_return_pct",
                       value=-3.21, unit="percent", source=f"NSE_OHLCV_{symbol}_FY2025"),
    ]


@pytest.fixture
def fetches(monkeypatch):
    calls: list[tuple] = []

    def fake_compute(symbol, start_fy, end_fy):
        calls.append((symbol, start_fy, end_fy))
        return _rows(symbol)

    monkeypatch.setattr(fund, "_compute_full_fundamentals", fake_compute)
    return calls


@pytest.fixture
def today(monkeypatch):
    import app.data.nse as nse

    state = {"d": date(2026, 12, 4)}
    monkeypatch.setattr(nse, "ist_today", lambda: state["d"])
    return state


def _data(rows):
    return [r.model_dump(exclude={"fact_id", "created_at"}) for r in rows]


def test_cache_hit_avoids_fetch_and_round_trips_exactly(fetches, today):
    first = fund.get_full_fundamentals("tcs", start_fy=2024, end_fy=2025)
    second = fund.get_full_fundamentals("TCS", start_fy=2024, end_fy=2025)
    assert len(fetches) == 1
    assert _data(second) == _data(first) == _data(_rows("TCS"))
    assert all(isinstance(r, FundamentalRow) for r in second)
    assert [r.source for r in second] == [r.source for r in first]
    assert second[1].value is None             # None survives JSON
    # Fresh Fact Store identity per load: the store upserts on fact_id.
    assert {r.fact_id for r in first}.isdisjoint({r.fact_id for r in second})
    path = fund._fundamentals_cache_path("TCS", 2024, 2025)
    assert path.name == "TCS_FY2024-2025_2026-12-04.json" and path.is_file()


def test_corrupt_cache_file_refetches_and_heals(fetches, today):
    fund.get_full_fundamentals("INFY", start_fy=2024, end_fy=2025)
    path = fund._fundamentals_cache_path("INFY", 2024, 2025)
    for bad in ("{not json", json.dumps({"version": 1, "rows": [{"symbol": "INFY"}]}),
                json.dumps({"version": 99, "rows": []}), ""):
        path.write_text(bad)
        rows = fund.get_full_fundamentals("INFY", start_fy=2024, end_fy=2025)
        assert _data(rows) == _data(_rows("INFY"))
    assert len(fetches) == 5
    fund.get_full_fundamentals("INFY", start_fy=2024, end_fy=2025)   # rewritten file is valid again
    assert len(fetches) == 5


def test_new_ist_day_refetches(fetches, today):
    fund.get_full_fundamentals("SBIN", start_fy=2024, end_fy=2025)
    fund.get_full_fundamentals("SBIN", start_fy=2024, end_fy=2025)
    assert len(fetches) == 1
    today["d"] = date(2026, 12, 5)
    fund.get_full_fundamentals("SBIN", start_fy=2024, end_fy=2025)
    assert len(fetches) == 2


def test_different_fy_range_is_a_different_entry(fetches, today):
    fund.get_full_fundamentals("TCS", start_fy=2024, end_fy=2025)
    fund.get_full_fundamentals("TCS", start_fy=2023, end_fy=2025)
    assert len(fetches) == 2


def test_empty_result_is_not_cached(monkeypatch, today):
    calls = []
    monkeypatch.setattr(fund, "_compute_full_fundamentals", lambda *a: calls.append(a) or [])
    assert fund.get_full_fundamentals("GHOST", start_fy=2024, end_fy=2025) == []
    assert fund.get_full_fundamentals("GHOST", start_fy=2024, end_fy=2025) == []
    assert len(calls) == 2


def test_kite_tiers_never_share_a_cache_file(fetches, today):
    from app.data import kite

    with kite.operator_scope():
        operator_path = fund._fundamentals_cache_path("TCS", 2024, 2025)
        fund.get_full_fundamentals("TCS", start_fy=2024, end_fy=2025)
    with kite.caller_scope(kite.PUBLIC):
        public_path = fund._fundamentals_cache_path("TCS", 2024, 2025)
        fund.get_full_fundamentals("TCS", start_fy=2024, end_fy=2025)
    assert operator_path != public_path
    assert len(fetches) == 2


def test_unwritable_cache_dir_does_not_break_the_request(fetches, today, monkeypatch, tmp_path):
    blocker = tmp_path / "file_not_dir"
    blocker.write_text("x")
    monkeypatch.setattr(fund, "_FUNDAMENTALS_CACHE_DIR", blocker / "sub")
    rows = fund.get_full_fundamentals("TCS", start_fy=2024, end_fy=2025)
    assert _data(rows) == _data(_rows("TCS"))


def test_real_pipeline_rows_round_trip(monkeypatch, today):
    """End-to-end through the real combining code with stubbed providers."""
    monkeypatch.setattr(fund, "compute_statement_fundamentals", lambda s: _rows(s)[:2])
    monkeypatch.setattr(fund, "compute_market_fundamentals",
                        lambda s, fy: [r for r in _rows(s)[2:] if r.fiscal_year == fy])
    first = fund.get_full_fundamentals("TCS", start_fy=2024, end_fy=2025)
    monkeypatch.setattr(fund, "compute_statement_fundamentals",
                        lambda s: pytest.fail("refetched on a cache hit"))
    second = fund.get_full_fundamentals("TCS", start_fy=2024, end_fy=2025)
    assert _data(second) == _data(first) and len(first) == 3
