"""Known feed faults are removed; real moves and repaired data are left alone."""

import numpy as np
import pandas as pd
import pytest

from app.data.price_corrections import FIRST_VALID_DATE, PRICE_BREAKS, correct_adjusted_close

DAYS = pd.to_datetime(["2026-04-27", "2026-04-28", "2026-04-29", "2026-04-30", "2026-05-04"])
VEDL = pd.Series([742.50, 739.30, 773.60, 271.55, 294.65], index=DAYS)   # closes as served by Yahoo


def test_break_day_becomes_flat_and_other_returns_are_unchanged():
    before, after = VEDL.pct_change(), correct_adjusted_close("VEDL", VEDL).pct_change()
    assert after.loc["2026-04-30"] == pytest.approx(0.0)
    others = DAYS[[1, 2, 4]]
    np.testing.assert_allclose(after[others], before[others])
    assert correct_adjusted_close("VEDL", VEDL).iloc[-1] == VEDL.iloc[-1]   # today's price is untouched


def test_nothing_happens_once_the_provider_repairs_the_series():
    repaired = VEDL.where(VEDL.index >= "2026-04-30", VEDL * 0.36)
    pd.testing.assert_series_equal(correct_adjusted_close("VEDL", repaired), repaired)


def test_unlisted_crash_is_kept():
    pd.testing.assert_series_equal(correct_adjusted_close("INDUSINDBK", VEDL), VEDL)


def test_window_entirely_after_or_before_the_break():
    for part in (VEDL.loc["2026-04-30":], VEDL.loc[:"2026-04-29"]):
        pd.testing.assert_series_equal(correct_adjusted_close("VEDL", part), part)


def test_gap_on_the_ex_date_and_stale_prefix():
    gap = VEDL.copy()
    gap.loc["2026-04-30"] = np.nan
    fixed = correct_adjusted_close("VEDL", gap)
    assert fixed.dropna().pct_change().loc["2026-05-04"] == pytest.approx(0.0)
    s = pd.Series(1.0, index=pd.to_datetime(["2010-01-07", "2010-01-08"]))
    assert correct_adjusted_close("NESTLEIND", s).isna().tolist() == [True, False]


def test_every_entry_has_a_valid_date():
    for day in [*(d for d, _ in PRICE_BREAKS.values()), *FIRST_VALID_DATE.values()]:
        assert pd.Timestamp(day).weekday() < 5
