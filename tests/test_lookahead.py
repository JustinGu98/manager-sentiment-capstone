"""Look-ahead tests: shock every input dated after T and check that nothing dated T or earlier changes.

Uses synthetic filings and returns so the tests run without the raw data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mgrsent import index as ix  # noqa: E402
from mgrsent import predict as pr  # noqa: E402
from mgrsent import timing as tm  # noqa: E402

MONTHS = pd.period_range("1997-01", "2012-12", freq="M")
T = pd.Period("2008-06", "M")


def _filings(seed=0, n=20000):
    rng = np.random.default_rng(seed)
    days = rng.integers(0, (MONTHS[-1].end_time - MONTHS[0].start_time).days, n)
    date = MONTHS[0].start_time + pd.to_timedelta(days, "D")
    nw = rng.integers(2000, 50000, n)
    return pd.DataFrame({"date": date, "ym": date.to_period("M"), "ffind": rng.integers(1, 49, n),
                         "n_words": nw, "n_pos": rng.binomial(nw, 0.006), "n_neg": rng.binomial(nw, 0.016),
                         "form": "10-Q", "is_10k": False})


def _shock_filings(f):
    """Change tone and word counts of every filing dated after month T, and add new late filings."""
    g = f.copy()
    late = g["ym"] > T
    g.loc[late, "n_neg"] = g.loc[late, "n_neg"] * 3 + 7
    g.loc[late, "n_pos"] = 0
    extra = g[late].head(500).copy()
    extra["n_pos"] = extra["n_words"] // 2
    return pd.concat([g, extra], ignore_index=True)


def _returns(seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1980-01", "2012-12", freq="M")
    return pd.Series(rng.normal(0.6, 4.5, len(idx)), idx), pd.Series(0.2, idx)


def _shock_series(s):
    s = s.copy()
    s.loc[s.index > T] = s.loc[s.index > T] * -5 + 10
    return s


def _same_up_to_T(a, b):
    a, b = a.loc[:str(T)], b.loc[:str(T)]
    pd.testing.assert_frame_equal(a.to_frame() if isinstance(a, pd.Series) else a,
                                  b.to_frame() if isinstance(b, pd.Series) else b, check_exact=False, rtol=1e-12)


@pytest.mark.parametrize("by,min_count", [(None, 1), ("ffind", 10)])
def test_index_ignores_later_filings(by, min_count):
    f = _filings()
    a = ix.pooled_ma(f, MONTHS, 4, "net", by=by, min_count=min_count)
    b = ix.pooled_ma(_shock_filings(f), MONTHS, 4, "net", by=by, min_count=min_count)
    _same_up_to_T(a, b)
    assert not np.allclose(a.loc[str(T + 1):].fillna(0).values, b.loc[str(T + 1):].fillna(0).values)


def test_filing_enters_its_own_month_not_earlier():
    f = _filings()
    a = ix.pooled_ma(f, MONTHS, 4)["all"]
    g = f.copy()
    g.loc[g["ym"] == T, "n_pos"] = g.loc[g["ym"] == T, "n_words"]   # shock filings dated in month T only
    b = ix.pooled_ma(g, MONTHS, 4)["all"]
    assert np.allclose(a.loc[:str(T - 1)], b.loc[:str(T - 1)], equal_nan=True)
    assert not np.isclose(a.loc[T], b.loc[T])


@pytest.mark.parametrize("fn", ["detrend", "standardise_expanding"])
def test_transforms_are_causal(fn):
    f = _filings()
    x = ix.pooled_ma(f, MONTHS, 4, by="ffind", min_count=10)
    y = ix.pooled_ma(_shock_filings(f), MONTHS, 4, by="ffind", min_count=10)
    tr = (lambda z: ix.detrend(z, 36, 12)) if fn == "detrend" else (lambda z: ix.standardise_expanding(z, "1997-04"))
    _same_up_to_T(tr(x), tr(y))


def test_oos_forecasts_use_past_data_only():
    r, _ = _returns()
    x = ix.pooled_ma(_filings(), MONTHS, 4)["all"]
    for h in (1, 3):
        a = pr.oos_forecasts(r, x, h, "1997-04", "2002-01", "2012-12")
        b = pr.oos_forecasts(_shock_series(r), _shock_series(x), h, "1997-04", "2002-01", "2012-12")
        cols = ["f_model", "f_bench", "slope"]
        # forecasts formed at the end of t <= T use returns and predictors dated t or earlier only
        pd.testing.assert_frame_equal(a.loc[:str(T), cols], b.loc[:str(T), cols])


def test_oos_forecast_ignores_return_of_target_month():
    r, _ = _returns()
    x = ix.pooled_ma(_filings(), MONTHS, 4)["all"]
    a = pr.oos_forecasts(r, x, 1, "1997-04", "2002-01", "2012-12")
    r2 = r.copy()
    r2.loc[T + 1] = 1e6                     # the return being forecast at the end of T
    b = pr.oos_forecasts(r2, x, 1, "1997-04", "2002-01", "2012-12")
    assert a.loc[T, "f_model"] == b.loc[T, "f_model"] and a.loc[T, "f_bench"] == b.loc[T, "f_bench"]


def test_timing_weights_use_past_data_only():
    r, rf = _returns()
    x = ix.pooled_ma(_filings(), MONTHS, 4)["all"]
    fa = pr.oos_forecasts(r, x, 1, "1997-04", "2002-01", "2012-12")
    fb = pr.oos_forecasts(_shock_series(r), x, 1, "1997-04", "2002-01", "2012-12")
    wa = tm.allocate(fa["f_model"], r, rf, 5, 0, 1.5, 60)["w"]
    wb = tm.allocate(fb["f_model"], _shock_series(r), rf, 5, 0, 1.5, 60)["w"]
    # the weight held over month t+1 is chosen at the end of t: weights held in months <= T+1 must not change
    assert np.allclose(wa.loc[:str(T + 1)], wb.loc[:str(T + 1)])


def _mixed_forms(f, seed=3):
    rng = np.random.default_rng(seed)
    g = f.copy()
    g["is_10k"] = rng.random(len(g)) < 0.25
    g["form"] = np.where(g["is_10k"], "10-K", "10-Q")
    g.loc[g["is_10k"], "n_pos"] += (g.loc[g["is_10k"], "n_words"] * 0.002).astype(int)   # annual forms sound happier
    return g


@pytest.mark.parametrize("by", [None, "ffind"])
def test_seasonal_adjustment_is_causal(by):
    """Form-type adjusted tone of filings dated T or earlier, and the adjusted index, ignore later filings."""
    f = _mixed_forms(_filings())
    g = _shock_filings(f)
    g.loc[g["ym"] > T, "is_10k"] = ~g.loc[g["ym"] > T, "is_10k"]          # also flip later form types
    fb = ix.form_gap(f, MONTHS)["all"]
    a = ix.seasonal_adjust(f, MONTHS, by, fallback=fb)
    b = ix.seasonal_adjust(g, MONTHS, by, fallback=ix.form_gap(g, MONTHS)["all"])
    early = f["ym"] <= T
    np.testing.assert_allclose(a[early].values, b.iloc[:len(f)][early].values, equal_nan=True)
    f2, g2 = f.assign(adj=a), g.assign(adj=b)
    _same_up_to_T(ix.pooled_ma(f2, MONTHS, 4, "adj", by=by), ix.pooled_ma(g2, MONTHS, 4, "adj", by=by))


def test_seasonal_gap_excludes_own_month():
    """The gap applied in month t uses filings dated t-36..t-1 only: changing month-t filings leaves gap_t."""
    f = _mixed_forms(_filings())
    g = f.copy()
    g.loc[g["ym"] == T, "n_pos"] = 0
    pd.testing.assert_series_equal(ix.form_gap(f, MONTHS)["all"].loc[:str(T)], ix.form_gap(g, MONTHS)["all"].loc[:str(T)])


def test_detrend_min_obs_causal():
    rng = np.random.default_rng(5)
    x = pd.DataFrame(rng.normal(size=(len(MONTHS), 3)), index=MONTHS)
    x.iloc[100:110, 0] = np.nan
    _same_up_to_T(ix.detrend(x, 36, 12, 24), ix.detrend(_shock_series(x), 36, 12, 24))
    assert ix.detrend(x, 36, 12, 24).iloc[115:146, 0].notna().all()     # a 10-month gap no longer blanks 36 months


def test_seasonal_adjustment_keeps_quarterly_and_drops_unadjusted_annual():
    """Before a form-type gap exists, quarterly filings keep their raw tone and annual filings are dropped
    (NaN), so they cannot enter the pooled mean as zeros."""
    months = pd.period_range("2000-01", "2000-06", freq="M")
    f = pd.DataFrame({"ym": pd.PeriodIndex(["2000-01"] * 4 + ["2000-06"] * 2, freq="M"),
                      "is_10k": [True, False, False, True, False, True],
                      "n_pos": [5.0, 3, 2, 4, 1, 6], "n_neg": [1.0, 1, 1, 2, 0, 1], "n_words": [100.0] * 6})
    adj = ix.seasonal_adjust(f, months, None, window=36, min_filings=20)
    raw = (f["n_pos"] - f["n_neg"]) / f["n_words"]
    q = ~f["is_10k"]
    assert np.allclose(adj[q], raw[q])
    assert adj[f["is_10k"]].isna().all()
    kept = ix.drop_unadjusted(f.assign(tone_used=adj))
    assert list(kept.index) == list(f.index[q])
