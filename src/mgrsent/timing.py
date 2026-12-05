"""Mean-variance market timing (paper Section 4.2, Eqs. 13-15).

At the end of month t the investor holds w_t = (1/gamma) * f_t / var_t in equities over month t+1, where f_t is
the forecast of the month t+1 excess return and var_t the variance of monthly excess returns over months
t-59..t (all known at t). w_t is clipped to [w_min, w_max]. Portfolio return R_p,t+1 = w_t r_t+1 + rf_t+1.
Transaction costs: cost per unit of change in the equity weight relative to the drifted weight.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def weights(f: pd.Series, r: pd.Series, gamma: float, w_min: float, w_max: float, var_window: int) -> pd.Series:
    """Equity weight chosen at the end of each formation month t (index t)."""
    var = (r / 100.0).rolling(var_window, min_periods=var_window).var()
    return pd.Series([float(np.clip((ft / 100.0) / (gamma * var.loc[t]), w_min, w_max)) for t, ft in f.items()],
                     index=f.index, dtype=float)


def hold(w: pd.Series, r: pd.Series, rf: pd.Series, cost_bp: float = 0.0) -> pd.DataFrame:
    """Hold equity weight w_t (index = formation month t) over month t+1. Returns, indexed by return month:
    w, turnover (change from the drifted weight; 0 in the first month), rp (net, decimal), rp_excess."""
    rd, rfd = r / 100.0, rf / 100.0
    rows, w_prev, rp_prev, rm_prev = [], None, None, None
    for t, w in w.items():
        m = t + 1
        if w_prev is None:
            turn = 0.0
        else:
            drift = w_prev * (1 + rm_prev) / (1 + rp_prev)          # equity share after last month's returns
            turn = abs(w - drift)
        rp_gross = w * rd.loc[m] + rfd.loc[m]
        rp = rp_gross - cost_bp / 1e4 * turn
        rows.append((m, w, turn, rp, rp - rfd.loc[m]))
        w_prev, rp_prev, rm_prev = w, rp_gross, rd.loc[m] + rfd.loc[m]
    out = pd.DataFrame(rows, columns=["m", "w", "turnover", "rp", "rp_excess"]).set_index("m")
    out.index = pd.PeriodIndex(out.index, freq="M")
    return out


def allocate(f: pd.Series, r: pd.Series, rf: pd.Series, gamma: float, w_min: float, w_max: float,
             var_window: int, cost_bp: float = 0.0) -> pd.DataFrame:
    """f indexed by formation month t (percent); r, rf monthly in percent indexed by return month.
    Returns, indexed by return month t+1: w, turnover, rp (net, decimal), rp_excess (net, decimal)."""
    return hold(weights(f, r, gamma, w_min, w_max, var_window), r, rf, cost_bp)


def cer(rp: pd.Series, gamma: float) -> float:
    """Certainty equivalent return per month (Eq. 15), decimal."""
    return float(rp.mean() - 0.5 * gamma * rp.var())


def sharpe(rx: pd.Series) -> float:
    """Monthly Sharpe ratio of an excess-return series."""
    return float(rx.mean() / rx.std())


def timing_stats(fc: pd.DataFrame, r: pd.Series, rf: pd.Series, gamma: float, w_min: float, w_max: float,
                 var_window: int, cost_bp: float) -> dict:
    """CER gain (annualised, percent) of the predictive forecast over the historical mean, Sharpe ratios."""
    pm = allocate(fc["f_model"], r, rf, gamma, w_min, w_max, var_window, cost_bp)
    pb = allocate(fc["f_bench"], r, rf, gamma, w_min, w_max, var_window, cost_bp)
    return {"cer_gain": 1200 * (cer(pm["rp"], gamma) - cer(pb["rp"], gamma)), "sharpe": sharpe(pm["rp_excess"]),
            "sharpe_bench": sharpe(pb["rp_excess"]), "turnover": float(pm["turnover"].mean()),
            "w_mean": float(pm["w"].mean()), "n": len(pm)}
