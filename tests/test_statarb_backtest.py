"""Regression tests for pair backtest accounting."""

import numpy as np
import pandas as pd
import pytest

import app.quant.statarb_backtest as sb
from app.quant.statarb_backtest import backtest_pair, pair_leg_weights


def test_pair_metrics_use_compounded_daily_equity_curve():
    rng = np.random.RandomState(7)
    index = pd.bdate_range("2015-01-01", periods=500)
    base = 100 * np.exp(np.cumsum(0.005 * rng.randn(len(index))))
    a = pd.Series(base, index=index)
    b = pd.Series(base * np.exp(0.02 * rng.randn(len(index))), index=index)
    result = backtest_pair(
        a, b, lookback=30, use_kalman=False, max_holding_days=30,
    )
    compounded = float((1.0 + result.daily_returns).prod() - 1.0)
    assert result.total_return == round(compounded, 6)
    assert np.isfinite(result.sharpe_ratio)


def _differently_priced_pair(n=900):
    rng = np.random.RandomState(11)
    index = pd.bdate_range("2018-01-01", periods=n)
    b = 150 + np.cumsum(rng.randn(n))
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.93 * spread[i - 1] + 2.5 * rng.randn()
    return pd.Series(1.5 * b + 300 + spread, index=index), pd.Series(b, index=index)


def test_legs_are_sized_by_shares_not_by_the_price_hedge_ratio():
    # 1 share at 500 against 1.5 shares at 150: 69 % / 31 % of capital, not 40 % / 60 %.
    a, b = pair_leg_weights(-1, 1.5, 500, 150, 500, 150)
    assert (a, b) == pytest.approx((-500 / 725, 225 / 725))
    # Share counts stay fixed, so a move of exactly the hedge ratio earns nothing.
    moved = pair_leg_weights(-1, 1.5, 503, 152, 500, 150)
    assert sum(moved) - sum((a, b)) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        pair_leg_weights(1, 1.0, 100, 100, float("nan"), 100)


def test_daily_returns_and_trade_records_reconcile_with_all_costs(monkeypatch):
    seen = {}
    real = sb.compute_metrics

    def capture(returns, trades=None, **kw):
        seen["trades"] = trades
        return real(returns, trades=trades, **kw)

    monkeypatch.setattr(sb, "compute_metrics", capture)
    a, b = _differently_priced_pair()
    r = backtest_pair(a, b, use_kalman=False)
    assert r.n_trades >= 3
    # Every rupee in the equity curve belongs to a trade, entry cost included.
    assert seen["trades"].sum() == pytest.approx(r.daily_returns.sum())

    # Independent replay from the published leg weights and entry points.
    w = r.leg_weights
    held = r.positions.shift(1).fillna(0) != 0
    expected = pd.Series(0.0, index=w.index)
    ra, rb = a.reindex(w.index).pct_change(), b.reindex(w.index).pct_change()
    expected[held] = (w["a"].shift(1) * ra + w["b"].shift(1) * rb)[held]
    entries = (r.positions != 0) & ((r.positions != r.positions.shift(1).fillna(0)) | (r.entry_hedge != r.entry_hedge.shift(1)))
    exits = held & ((r.positions == 0) | entries)
    expected -= 15 / 10_000 * (entries.astype(int) + exits.astype(int))
    if r.positions.iloc[-1] != 0:
        expected.iloc[-1] -= 15 / 10_000
    pd.testing.assert_series_equal(expected, r.daily_returns, check_names=False, atol=1e-12)
