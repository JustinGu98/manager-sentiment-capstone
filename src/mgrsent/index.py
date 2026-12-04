"""Manager sentiment indices from firm-level filing tone.

Timing: a filing dated in month t enters the index value for month t, which is known at the end of month t and
is used only to forecast returns of month t+1 onwards. Every transformation here (moving average, detrending,
standardisation) uses index values up to and including t, never later ones.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TONES = {
    "net": lambda f: (f["n_pos"] - f["n_neg"]) / f["n_words"],   # paper: (positive - negative) / total words
    "pos": lambda f: f["n_pos"] / f["n_words"],                  # S_FSP
    "neg": lambda f: -f["n_neg"] / f["n_words"],                 # S_FSN (sign: higher = more optimistic)
}


def monthly_sums(f: pd.DataFrame, months: pd.PeriodIndex, tone: str = "net", by: str | None = None,
                 weight: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per month (and group): sum of (weighted) firm tone and sum of weights (count when unweighted).
    Months without filings get zero sums."""
    t = TONES[tone](f)
    w = pd.Series(1.0, index=f.index) if weight is None else f[weight].astype(float)
    g = [f["ym"]] if by is None else [f["ym"], f[by]]
    s = (t * w).groupby(g).sum()
    n = w.groupby(g).sum()
    c = f["ym"].groupby(g).size()
    if by is not None:
        s, n, c = s.unstack(), n.unstack(), c.unstack()
    else:
        s, n, c = s.to_frame("all"), n.to_frame("all"), c.to_frame("all")
    return (s.reindex(months).fillna(0.0), n.reindex(months).fillna(0.0), c.reindex(months).fillna(0).astype(int))


def pooled_ma(f: pd.DataFrame, months: pd.PeriodIndex, ma: int = 4, tone: str = "net", by: str | None = None,
              weight: str | None = None, min_count: int = 1) -> pd.DataFrame:
    """Trailing `ma`-month moving average of monthly mean tone, weighted by the number of filings in each month
    (paper, p. 129). This equals the pooled mean tone of all filings dated t-ma+1..t. Cells with fewer than
    `min_count` filings in the window are NaN. The first ma-1 months are NaN."""
    s, n, c = monthly_sums(f, months, tone, by, weight)
    S = s.rolling(ma, min_periods=ma).sum()
    N = n.rolling(ma, min_periods=ma).sum()
    C = c.rolling(ma, min_periods=ma).sum()
    out = S / N
    return out.where(C >= min_count)


def standardise_full(x: pd.Series, start: str, end: str) -> pd.Series:
    """In-sample standardisation over [start, end] (as the paper's in-sample tables). Not used out of sample."""
    w = x.loc[start:end]
    return (x - w.mean()) / w.std()


def standardise_expanding(x: pd.DataFrame | pd.Series, start: str, min_obs: int = 12):
    """Recursive standardisation: value at t uses the mean and sd of observations from `start` to t."""
    w = x.loc[start:]
    m = w.expanding(min_periods=min_obs).mean()
    s = w.expanding(min_periods=min_obs).std()
    return (w - m) / s


def detrend(x: pd.DataFrame | pd.Series, window: int = 36, min_sd_obs: int = 12):
    """Approved long-sample predictor: tone minus its own trailing `window`-month mean (months t-window+1..t),
    divided by the expanding standard deviation of that deviation (all observations up to t). Applied column by
    column, i.e. within each industry for the panel."""
    dev = x - x.rolling(window, min_periods=window).mean()
    sd = dev.expanding(min_periods=min_sd_obs).std()
    return dev / sd
