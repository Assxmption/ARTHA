"""
Deflated Sharpe ratio (Bailey & Lopez de Prado, 2014).

Corrects an observed Sharpe ratio for the number of trials, the skewness and
kurtosis of returns, and the sample length.  All Sharpe ratios here are per
observation (daily), NOT annualised; kurtosis is non-excess (normal = 3).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import kurtosis, norm, skew

from app.quant.backtest import RISK_FREE_RATE, daily_risk_free

EULER_GAMMA = 0.5772156649015329


def daily_sharpe(returns: Sequence[float], risk_free_rate: float = RISK_FREE_RATE) -> float:
    """Per-observation Sharpe, using the same risk-free convention as compute_metrics."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    if sd < 1e-12:
        return 0.0
    return float((r.mean() - daily_risk_free(risk_free_rate)) / sd)


def expected_max_sharpe(trial_sharpe_std: float, n_trials: int) -> float:
    """SR0: the best Sharpe expected from n_trials strategies with no skill."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if n_trials == 1:
        return 0.0
    return trial_sharpe_std * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
        + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * math.e))
    )


def probabilistic_sharpe(
    returns: Sequence[float], benchmark: float = 0.0, risk_free_rate: float = RISK_FREE_RATE
) -> float:
    """P(true Sharpe > benchmark), allowing for non-normal returns."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 3 or r.std(ddof=1) < 1e-12:
        return float("nan")
    sr = daily_sharpe(r, risk_free_rate)
    variance = 1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) / 4 * sr**2
    if variance <= 0:
        return float("nan")
    return float(norm.cdf((sr - benchmark) * math.sqrt(len(r) - 1) / math.sqrt(variance)))


def deflated_sharpe(
    returns: Sequence[float],
    trial_sharpes: Sequence[float],
    risk_free_rate: float = RISK_FREE_RATE,
) -> dict:
    """
    DSR of ``returns`` given the daily Sharpe ratio of every trial run,
    including the one being tested.  With a single trial there is no selection
    to correct for, so the benchmark is zero.
    """
    trials = np.asarray(trial_sharpes, dtype=float)
    if len(trials) == 0:
        raise ValueError("deflated_sharpe needs at least one trial")
    if not np.isfinite(trials).all():
        # Dropping a broken trial would understate the selection effect.
        raise ValueError("every trial Sharpe ratio must be finite")
    spread = float(trials.std(ddof=1)) if len(trials) > 1 else 0.0
    sr0 = expected_max_sharpe(spread, len(trials))
    return {
        "dsr": probabilistic_sharpe(returns, sr0, risk_free_rate),
        "sr0_annualized": float(sr0 * math.sqrt(252)),
        "n_trials": len(trials),
    }
