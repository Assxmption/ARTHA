import numpy as np
import pytest

from app.quant.backtest import compute_metrics
from app.quant.deflated_sharpe import (
    daily_sharpe, deflated_sharpe, expected_max_sharpe, probabilistic_sharpe,
)


def test_daily_sharpe_matches_compute_metrics():
    import pandas as pd
    r = np.random.default_rng(1).normal(0.001, 0.01, 800)
    assert daily_sharpe(r) * np.sqrt(252) == pytest.approx(
        compute_metrics(pd.Series(r)).sharpe_ratio, abs=1e-4)


def test_expected_max_matches_simulation():
    rng = np.random.default_rng(2)
    simulated = rng.normal(0, 0.05, (40_000, 20)).max(axis=1).mean()
    assert expected_max_sharpe(0.05, 20) == pytest.approx(simulated, rel=0.03)


def test_paper_worked_example():
    # Bailey & Lopez de Prado (2014): SR 2.5 annual, T=1250, skew -3, kurtosis 10,
    # N=100 trials, annual trial variance 1/2 -> SR0 ~ 0.1132 daily, DSR ~ 0.9004.
    from scipy.stats import norm
    sr0 = expected_max_sharpe(np.sqrt(0.5 / 250), 100)
    assert sr0 == pytest.approx(0.1132, abs=5e-4)
    sr = 2.5 / np.sqrt(250)
    dsr = norm.cdf((sr - sr0) * np.sqrt(1249) / np.sqrt(1 + 3 * sr + 9 / 4 * sr**2))
    assert dsr == pytest.approx(0.9004, abs=5e-3)


def test_more_trials_lower_the_dsr():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0012, 0.01, 1000)
    few, many = rng.normal(0, 0.04, 3), rng.normal(0, 0.04, 300)
    assert deflated_sharpe(r, many)["dsr"] < deflated_sharpe(r, few)["dsr"]


def test_edge_cases():
    assert np.isnan(probabilistic_sharpe([0.0] * 50))
    assert daily_sharpe([0.01]) == 0.0
    assert expected_max_sharpe(0.1, 1) == 0.0
    r = np.random.default_rng(4).normal(0.001, 0.01, 300)
    assert deflated_sharpe(r, [daily_sharpe(r)])["dsr"] == probabilistic_sharpe(r)   # nothing to deflate
    with pytest.raises(ValueError):
        deflated_sharpe(r, [])
    with pytest.raises(ValueError, match="finite"):
        deflated_sharpe(r, [0.1, float("nan")])      # a broken trial must not shrink the count
