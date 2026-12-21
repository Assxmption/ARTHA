"""
Statistical Arbitrage Backtester
==================================
Converts PairSignal sequences from statarb.py into a daily return stream
that can be fed into the multi-strategy portfolio engine.

Design:
  - Takes a cointegrated pair's price series + signal series
  - Simulates long/short spread trades based on z-score signals
  - Produces a daily return series (dollar-neutral, market-neutral)
  - Transaction costs modeled (brokerage + impact)

The output is a pd.Series of daily returns that the multi_strategy.py
engine can combine with other strategy sleeves.

All computation is deterministic (AGENTS.md rule 1).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from app.quant.statarb import (
    MAX_HOLDING_DAYS,
    ZSCORE_ENTRY,
    ZSCORE_EXIT,
    ZSCORE_STOP,
    test_cointegration,
    generate_pair_signals,
    discover_pairs,
    PairSignal,
    CointPair,
)
from app.quant.backtest import DEFAULT_BROKERAGE_BPS, DEFAULT_IMPACT_BPS, compute_metrics

logger = logging.getLogger(__name__)

# Cost of trading once, in bp of the notional traded.  Both legs together are
# one unit of gross capital, so this is charged once at entry and once at exit.
COST_BPS_PER_SIDE = DEFAULT_BROKERAGE_BPS + DEFAULT_IMPACT_BPS


def pair_leg_weights(
    position: int, hedge: float, price_a: float, price_b: float,
    entry_price_a: float, entry_price_b: float,
) -> tuple[float, float]:
    """
    Signed value of each leg as a fraction of the capital put in at entry.

    The spread is ``A − h·B`` in prices, so one share of A is held against h
    shares of B.  Sizing the legs 1 : h by *value* instead would trade a
    different spread from the one that was tested.
    """
    gross = entry_price_a + abs(hedge) * entry_price_b
    if not (np.isfinite(gross) and gross > 0):
        raise ValueError(f"invalid entry prices for a pair: {entry_price_a}, {entry_price_b}, hedge {hedge}")
    return position * price_a / gross, -position * hedge * price_b / gross


@dataclass
class PairBacktestResult:
    """Result from backtesting a single pair."""
    symbol_a: str
    symbol_b: str
    n_trades: int
    winning_trades: int
    losing_trades: int
    total_return: float         # Cumulative return (decimal)
    annualized_return: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    avg_holding_days: float
    daily_returns: pd.Series
    # Position held *after* each session's close (+1 long A/short B, -1
    # short A/long B, 0 flat) and the hedge ratio fixed at entry; lets a
    # replay know exactly what was open going into the next session.
    positions: Optional[pd.Series] = None
    entry_hedge: Optional[pd.Series] = None
    # Signed leg values after each close (columns "a", "b"), as fractions of
    # the pair's capital; zero when flat.
    leg_weights: Optional[pd.DataFrame] = None


def backtest_pair(
    series_a: pd.Series,
    series_b: pd.Series,
    symbol_a: str = "A",
    symbol_b: str = "B",
    capital_per_leg: float = 10_00_000,  # ₹10L per leg
    lookback: int = 60,
    use_kalman: bool = True,
    z_entry: float = ZSCORE_ENTRY,
    z_exit: float = ZSCORE_EXIT,
    z_stop: float = ZSCORE_STOP,
    max_holding_days: int = MAX_HOLDING_DAYS,
) -> PairBacktestResult:
    """
    Backtest a mean-reversion pairs trading strategy.

    Parameters
    ----------
    series_a, series_b : pd.Series
        Close prices for the two instruments.
    capital_per_leg : float
        Notional capital per leg (used for return calculation).
    lookback : int
        Rolling window for z-score calculation.
    use_kalman : bool
        Use Kalman filter for hedge ratio.
    z_entry, z_exit, z_stop : float
        Signal thresholds.
    max_holding_days : int
        Force-close after this many days (prevents zombie positions).

    Returns
    -------
    PairBacktestResult
    """
    # Generate signals
    signals = generate_pair_signals(
        series_a, series_b, symbol_a, symbol_b,
        lookback=lookback, use_kalman=use_kalman,
        z_entry=z_entry, z_exit=z_exit, z_stop=z_stop,
    )

    if len(signals) < 10:
        return PairBacktestResult(
            symbol_a=symbol_a, symbol_b=symbol_b,
            n_trades=0, winning_trades=0, losing_trades=0,
            total_return=0, annualized_return=0, sharpe_ratio=0,
            sortino_ratio=0, max_drawdown=0, avg_holding_days=0,
            daily_returns=pd.Series(dtype=float),
        )

    # Build signal DataFrame for vectorized simulation
    dates = [s.date for s in signals]
    z_scores = [s.z_score for s in signals]
    signal_types = [s.signal for s in signals]
    hedge_ratios = [s.hedge_ratio for s in signals]

    # Align prices to signal dates
    signal_dates = pd.DatetimeIndex([s.date for s in signals])
    price_a = series_a.reindex(signal_dates)
    price_b = series_b.reindex(signal_dates)

    # Simulate trades
    position = 0  # +1 = long A short B, -1 = short A long B, 0 = flat
    days_in_trade = 0
    entry_hedge_ratio = 0.0
    entry_a = entry_b = 0.0
    trade_pnl = 0.0  # Running P&L of the open trade, entry and exit costs included
    cost = COST_BPS_PER_SIDE / 10_000
    trades: list[float] = []  # Per-trade returns
    holding_days: list[int] = []

    # Daily P&L tracking
    daily_pnl = pd.Series(0.0, index=dates)
    positions = pd.Series(0, index=dates, dtype=int)
    entry_hedges = pd.Series(np.nan, index=dates, dtype=float)
    leg_weights = pd.DataFrame(0.0, index=dates, columns=["a", "b"])

    for i, sig in enumerate(signals):
        if i == 0:
            continue

        # Previous day's prices for daily P&L
        prev_a = float(price_a.iloc[i - 1])
        prev_b = float(price_b.iloc[i - 1])
        curr_a = float(price_a.iloc[i])
        curr_b = float(price_b.iloc[i])

        if position != 0:
            days_in_trade += 1

            # Share counts are fixed at entry, so the day's return is the
            # change in value of both legs over the capital put in.
            before = pair_leg_weights(position, entry_hedge_ratio, prev_a, prev_b, entry_a, entry_b)
            after = pair_leg_weights(position, entry_hedge_ratio, curr_a, curr_b, entry_a, entry_b)
            spread_ret = sum(after) - sum(before)
            daily_pnl.iloc[i] = spread_ret
            trade_pnl += spread_ret

            # Check exit conditions
            should_exit = (
                signal_types[i] == "EXIT"
                or signal_types[i] == "STOP"
                or days_in_trade >= max_holding_days
                # Also exit if signal reverses
                or (position == 1 and signal_types[i] == "SHORT_A_LONG_B")
                or (position == -1 and signal_types[i] == "LONG_A_SHORT_B")
            )

            if should_exit:
                daily_pnl.iloc[i] -= cost
                trades.append(trade_pnl - cost)
                holding_days.append(days_in_trade)
                position = 0
                days_in_trade = 0

        # Check entry conditions (only if flat)
        if position == 0:
            if signal_types[i] == "LONG_A_SHORT_B":
                position = 1
            elif signal_types[i] == "SHORT_A_LONG_B":
                position = -1
            if position != 0:
                days_in_trade = 0
                entry_hedge_ratio = float(hedge_ratios[i])
                entry_a, entry_b = curr_a, curr_b
                daily_pnl.iloc[i] -= cost
                trade_pnl = -cost

        positions.iloc[i] = position
        if position != 0:
            entry_hedges.iloc[i] = entry_hedge_ratio
            leg_weights.iloc[i] = pair_leg_weights(position, entry_hedge_ratio, curr_a, curr_b, entry_a, entry_b)

    # Force-close an open position at the final available observation so the
    # daily equity curve and trade accounting use the same realized horizon.
    if position != 0 and len(signals) > 1:
        last_index = len(signals) - 1
        daily_pnl.iloc[last_index] -= cost
        trades.append(trade_pnl - cost)
        holding_days.append(days_in_trade)

    # Compute metrics from compounded wealth, not arithmetic cumulative P&L.
    n_trades = len(trades)
    wins = sum(1 for t in trades if t > 0)
    losses = n_trades - wins
    metrics = compute_metrics(
        daily_pnl,
        trades=pd.Series(trades, dtype=float),
    )

    avg_hold = float(np.mean(holding_days)) if holding_days else 0.0

    return PairBacktestResult(
        symbol_a=symbol_a, symbol_b=symbol_b,
        n_trades=n_trades,
        winning_trades=wins, losing_trades=losses,
        total_return=metrics.total_return,
        annualized_return=metrics.annualized_return,
        sharpe_ratio=metrics.sharpe_ratio,
        sortino_ratio=metrics.sortino_ratio,
        max_drawdown=metrics.max_drawdown,
        avg_holding_days=round(avg_hold, 1),
        daily_returns=daily_pnl,
        positions=positions,
        entry_hedge=entry_hedges,
        leg_weights=leg_weights,
    )


def backtest_pair_universe(
    price_data: dict[str, pd.Series],
    pairs: Optional[list[CointPair]] = None,
    capital_per_leg: float = 10_00_000,
    lookback: int = 60,
    max_pairs: int = 10,
) -> dict[str, PairBacktestResult]:
    """
    Backtest all cointegrated pairs in a universe.

    Parameters
    ----------
    price_data : dict[str, pd.Series]
        Symbol → close price series.
    pairs : list[CointPair], optional
        Pre-discovered pairs. If None, discovers them.
    capital_per_leg : float
        Notional per leg.
    lookback : int
        Z-score lookback.
    max_pairs : int
        Maximum pairs to backtest (ranked by p-value).

    Returns
    -------
    dict[str, PairBacktestResult]
        Pair label → backtest result.
    """
    if pairs is None:
        pairs = discover_pairs(price_data)

    results = {}
    for pair in pairs[:max_pairs]:
        sa = price_data.get(pair.symbol_a)
        sb = price_data.get(pair.symbol_b)
        if sa is None or sb is None:
            continue

        label = f"{pair.symbol_a}/{pair.symbol_b}"
        result = backtest_pair(
            sa, sb, pair.symbol_a, pair.symbol_b,
            capital_per_leg=capital_per_leg,
            lookback=lookback,
        )
        results[label] = result
        logger.info(
            "Pair %s: %d trades, Sharpe %.3f, Return %.2f%%",
            label, result.n_trades, result.sharpe_ratio,
            result.total_return * 100,
        )

    return results
