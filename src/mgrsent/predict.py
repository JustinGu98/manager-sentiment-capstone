"""Predictive regressions, out-of-sample forecasts and forecast evaluation (paper Sections 3 and 4.1).

Conventions. Returns r_t are monthly excess returns in percent, indexed by the month they are earned in.
A predictor x_t is known at the end of month t. The h-month cumulative return R_{t->t+h} = r_{t+1}+...+r_{t+h}
is indexed by its formation month t. All out-of-sample estimates formed at the end of month t use only pairs
(x_s, R_{s->s+h}) with s+h <= t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def cum_ret(r: pd.Series, h: int) -> pd.Series:
    """R_{t->t+h} indexed by t (sum of the next h monthly excess returns, in percent)."""
    return sum(r.shift(-k) for k in range(1, h + 1))


def _ols_nw(y: np.ndarray, X: np.ndarray, lags: int):
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


# ---------------------------------------------------------------- in sample
def insample(r: pd.Series, x: pd.Series, h: int, start: str, end: str, nw_lags: int | None = None,
             boot_reps: int = 0, seed: int = 0) -> dict:
    """OLS of R_{t->t+h} on x_t for formation months t in [start, end-h], so that all returns lie inside
    [start+1, end]. x is used as given (standardise beforehand). Newey-West t with `nw_lags` (default h).
    Optional wild-bootstrap one-sided p-value for H0: beta = 0 vs HA: beta < 0 (paper, p. 132)."""
    lags = h if nw_lags is None else nw_lags
    last = pd.Period(end, "M") - h
    R = cum_ret(r, h)
    d = pd.concat([R.rename("y"), x.rename("x")], axis=1).loc[start:str(last)].dropna()
    X = sm.add_constant(d["x"].values)
    m = _ols_nw(d["y"].values, X, lags)
    out = {"h": h, "n": len(d), "alpha": m.params[0], "t_alpha": m.tvalues[0], "beta": m.params[1],
           "t_beta": m.tvalues[1], "r2": m.rsquared, "start": str(d.index[0]), "end": str(d.index[-1])}
    if boot_reps:
        out["p_boot"] = wild_bootstrap_p(r, x, h, start, end, lags, out["t_beta"], boot_reps, seed)
    return out


def wild_bootstrap_p(r: pd.Series, x: pd.Series, h: int, start: str, end: str, lags: int, t_obs: float,
                     reps: int, seed: int) -> float:
    """Wild bootstrap under the null of no predictability, following Huang, Jiang, Tu and Zhou (2015):
    r*_{t+1} = mean(r) + u_{t+1} e_t, x*_{t+1} = rho0 + rho1 x*_t + v_{t+1} e_t with a common N(0,1) draw e_t,
    which keeps the persistence of x and the correlation between return and predictor innovations.
    Returns the share of bootstrap t-statistics at or below the observed one (one-sided, beta < 0)."""
    d = pd.concat([r.shift(-1).rename("r1"), x.rename("x"), x.shift(-1).rename("x1")], axis=1)
    d = d.loc[start:str(pd.Period(end, "M") - 1)].dropna()
    u = (d["r1"] - d["r1"].mean()).values
    A = sm.add_constant(d["x"].values)
    rho = np.linalg.lstsq(A, d["x1"].values, rcond=None)[0]
    v = d["x1"].values - A @ rho
    n = len(d)
    rng = np.random.default_rng(seed)
    tb = np.empty(reps)
    for b in range(reps):
        e = rng.standard_normal(n)
        rs = d["r1"].mean() + u * e                           # r*_{t+1}, t = 0..n-1
        xs = np.empty(n)
        xs[0] = d["x"].values[rng.integers(n)]
        for t in range(1, n):
            xs[t] = rho[0] + rho[1] * xs[t - 1] + v[t - 1] * e[t - 1]
        Rs = np.convolve(rs, np.ones(h), "valid")              # R*_{t->t+h} = rs[t] + ... + rs[t+h-1]
        Xs = sm.add_constant(xs[:len(Rs)])
        tb[b] = _ols_nw(Rs, Xs, lags).tvalues[1]
    return float(np.mean(tb <= t_obs))


def r2_by_regime(r: pd.Series, x: pd.Series, regime: pd.Series, start: str, end: str) -> dict:
    """Paper Eq. (4): R^2 over months in a regime, using full-sample fitted residuals and the full-sample mean.
    `regime` is indexed by the return month (1 = in regime)."""
    d = pd.concat([r.rename("r"), x.shift(1).rename("x"), regime.rename("g")], axis=1)
    d = d.loc[str(pd.Period(start, "M") + 1):end].dropna()
    X = sm.add_constant(d["x"].values)
    e = d["r"].values - X @ np.linalg.lstsq(X, d["r"].values, rcond=None)[0]
    dm = d["r"].values - d["r"].mean()
    out = {}
    for name, mask in (("in", d["g"].values == 1), ("out", d["g"].values == 0)):
        out[name] = 1 - np.sum(e[mask] ** 2) / np.sum(dm[mask] ** 2)
    return out


# ---------------------------------------------------------------- out of sample
def oos_forecasts(r: pd.Series, x: pd.DataFrame | pd.Series, h: int, train_start: str, first_target: str,
                  last_target: str) -> pd.DataFrame:
    """Recursive (expanding) OLS forecasts of R_{t->t+h}, formed at the end of month t, for targets whose first
    month t+1 lies in [first_target, last_target - h + 1]. Training pairs: formation months s >= train_start with
    s + h <= t. The benchmark is the mean of the same training returns (historical average, paper Eq. 12).
    x may have several columns (multivariate OLS). Returns columns y, f_model, f_bench indexed by formation t."""
    X = x.to_frame() if isinstance(x, pd.Series) else x
    R = cum_ret(r, h)
    t0 = pd.Period(first_target, "M") - 1
    t1 = pd.Period(last_target, "M") - h
    rows = []
    for t in pd.period_range(t0, t1, freq="M"):
        tr = pd.concat([R.rename("y"), X], axis=1).loc[train_start:str(t - h)].dropna()
        xt = X.loc[t]
        if tr.empty or xt.isna().any():
            continue
        A = np.column_stack([np.ones(len(tr)), tr[X.columns].values])
        b = np.linalg.lstsq(A, tr["y"].values, rcond=None)[0]
        rows.append((t, R.loc[t], b[0] + xt.values @ b[1:], tr["y"].mean(), b[1] if X.shape[1] == 1 else np.nan))
    out = pd.DataFrame(rows, columns=["t", "y", "f_model", "f_bench", "slope"]).set_index("t")
    out.index = pd.PeriodIndex(out.index, freq="M")
    return out


def r2_os(fc: pd.DataFrame, mask=None) -> float:
    d = fc if mask is None else fc[mask]
    return 1 - np.sum((d["y"] - d["f_model"]) ** 2) / np.sum((d["y"] - d["f_bench"]) ** 2)


def clark_west(fc: pd.DataFrame, nw_lags: int = 0) -> tuple[float, float]:
    """Clark and West (2007) MSFE-adjusted statistic: t-statistic of the mean of
    f = (y - f_bench)^2 - [(y - f_model)^2 - (f_bench - f_model)^2]; one-sided p-value (upper tail).
    nw_lags = 0 is the standard statistic (paper); > 0 uses Newey-West standard errors."""
    f = (fc["y"] - fc["f_bench"]) ** 2 - ((fc["y"] - fc["f_model"]) ** 2 - (fc["f_bench"] - fc["f_model"]) ** 2)
    m = sm.OLS(f.values, np.ones(len(f))).fit(**({"cov_type": "HAC", "cov_kwds": {"maxlags": nw_lags}} if nw_lags else {}))
    t = float(m.tvalues[0])
    return t, float(1 - stats.norm.cdf(t))


def combination(fcs: list[pd.DataFrame]) -> pd.DataFrame:
    """Equal-weighted combination of several forecasts with the same benchmark (paper's S_C)."""
    out = fcs[0][["y", "f_bench"]].copy()
    out["f_model"] = pd.concat([f["f_model"] for f in fcs], axis=1).mean(axis=1)
    return out
