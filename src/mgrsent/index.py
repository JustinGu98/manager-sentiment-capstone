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
    t = f[tone] if tone in f.columns else TONES[tone](f)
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


def detrend(x: pd.DataFrame | pd.Series, window: int = 36, min_sd_obs: int = 12, min_obs: int | None = None):
    """Approved long-sample predictor: tone minus its own trailing `window`-month mean (months t-window+1..t,
    at least `min_obs` non-missing, approved 24 of 36), divided by the expanding standard deviation of that
    deviation (all observations up to t). Applied column by column, i.e. within each industry for the panel."""
    dev = x - x.rolling(window, min_periods=window if min_obs is None else min_obs).mean()
    sd = dev.expanding(min_periods=min_sd_obs).std()
    return dev / sd


# ---------------------------------------------------------------- form-type seasonal adjustment
def form_gap(f: pd.DataFrame, months: pd.PeriodIndex, by: str | None = None, window: int = 36,
             min_filings: int = 20, tone: str = "net") -> pd.DataFrame:
    """gap_t = mean tone of annual-form filings minus mean tone of quarterly-form filings, over filings dated
    t-window..t-1 (strictly before month t). Columns: groups (or 'all'). NaN where either form family has fewer
    than `min_filings` filings in the window."""
    out = {}
    for fam, mask in (("a", f["is_10k"]), ("q", ~f["is_10k"])):
        s, _, c = monthly_sums(f[mask], months, tone, by)
        S = s.shift(1).rolling(window, min_periods=1).sum()
        C = c.shift(1).rolling(window, min_periods=1).sum()
        out[fam] = (S / C).where(C >= min_filings)
    return out["a"] - out["q"]


def seasonal_adjust(f: pd.DataFrame, months: pd.PeriodIndex, by: str | None = None, window: int = 36,
                    min_filings: int = 20, fallback: pd.Series | None = None, tone: str = "net") -> pd.Series:
    """Form-type adjusted firm tone (decided 2026-12-04 before any Phase 2 out-of-sample run): annual-form
    filings dated in month t lose gap_t of their aggregation unit; quarterly-form filings are unchanged.
    With `by`, gaps are per group, and groups lacking `min_filings` per family use `fallback` (a market gap).
    An annual-form filing whose gap is still undefined (too few earlier filings) gets NaN tone and must be left
    out of the index (`drop_unadjusted`); quarterly-form filings are never NaN."""
    raw = TONES[tone](f)
    g = form_gap(f, months, by, window, min_filings, tone)
    if by is None:
        gap = f["ym"].map(g["all"])
    else:
        long = g.stack(future_stack=True).rename("gap")
        gap = pd.Series(long.reindex(pd.MultiIndex.from_arrays([f["ym"], f[by]])).values, index=f.index)
        if fallback is not None:
            gap = gap.fillna(f["ym"].map(fallback))
    annual = f["is_10k"].astype(bool)
    return raw.where(~annual, raw - gap)


def seasonal_adjust_prefix(f: pd.DataFrame, months: pd.PeriodIndex, window: int = 36, min_filings: int = 20,
                           tone: str = "net") -> pd.Series:
    """The adjustment as it was before the correction of 2026-12-05, kept only to report the correction's effect
    (deviations table): raw - is_10k * gap is NaN for every filing while the gap is undefined, and those NaN
    tones counted as zero in the pooled mean. Never used for a reported result."""
    g = form_gap(f, months, None, window, min_filings, tone)
    return TONES[tone](f) - f["is_10k"].astype(float) * f["ym"].map(g["all"])


def drop_unadjusted(f: pd.DataFrame, col: str = "tone_used") -> pd.DataFrame:
    """Filings without a usable tone (annual forms before a form-type gap exists) leave the index; otherwise
    their NaN tone would count as zero in the pooled mean."""
    return f[f[col].notna()]
