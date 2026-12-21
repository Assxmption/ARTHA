"""
Known faults in Yahoo's adjusted NSE closes.

Each entry is a price break that is not an economic return: a demerger whose
spun-off shares the feed never credits, or an adjustment applied to only part
of the history.  Genuine shocks (circuit hits, news) are never listed here
(AGENTS.md rule 7); every entry was checked against the corporate action.

A break is corrected only while it is still visible in the data, so nothing
happens once the provider repairs its series.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# symbol → (ex-date, what happened)
PRICE_BREAKS: dict[str, tuple[str, str]] = {
    "BAJAJHLDNG": ("2008-03-14", "Bajaj Auto demerger"),
    "BAJAJFINSV": ("2008-05-26", "first trade after the Bajaj Auto demerger"),
    "GRASIM": ("2010-05-26", "cement business demerger"),
    "ADANIENT": ("2015-06-03", "ports, power and transmission demerger"),
    "TRENT": ("2026-01-01", "June 2026 1.5-for-1 adjustment applied only back to this date"),
    "VEDL": ("2026-04-30", "four-way demerger"),
}

# symbol → first date with real quotes (earlier rows are stale, zero-volume prices)
FIRST_VALID_DATE: dict[str, str] = {"NESTLEIND": "2010-01-08"}

# A listed break is treated as still present only if the day moves at least this much.
MIN_BREAK_RETURN = 0.15


def correct_adjusted_close(symbol: str, close: pd.Series) -> pd.Series:
    """Return ``close`` with this symbol's known faults removed (a new series)."""
    out = close.astype(float).copy()
    if symbol in FIRST_VALID_DATE:
        out.loc[out.index < pd.Timestamp(FIRST_VALID_DATE[symbol])] = float("nan")
    if symbol not in PRICE_BREAKS:
        return out
    day, why = pd.Timestamp(PRICE_BREAKS[symbol][0]), PRICE_BREAKS[symbol][1]
    before, after = out.loc[out.index < day].dropna(), out.loc[out.index >= day].dropna()
    if before.empty or after.empty:
        return out
    factor = float(after.iloc[0] / before.iloc[-1])
    if abs(factor - 1.0) < MIN_BREAK_RETURN:
        return out
    # Rescaling every earlier price makes the break-day return 0 and leaves all others intact.
    out.loc[out.index < day] *= factor
    logger.info("%s: removed a %+.1f%% price break on %s (%s)", symbol, (factor - 1) * 100, day.date(), why)
    return out
