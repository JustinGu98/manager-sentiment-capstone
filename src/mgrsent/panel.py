"""Phase 2: long-sample market index, 48-industry panel (pre-registered criterion a) and industry rotation
(criterion b). Text of both criteria: config.yaml, success_criteria (committed in 479693e).

Timing: a predictor z_{i,t} is known at the end of month t and forecasts industry i's excess return of month t+1.
Every estimate behind a forecast formed at t (seasonal gap, detrending, standardisation, slope, historical mean,
portfolio ranks) uses data through t only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from . import bootstrap as bs
from . import index as ix


# ---------------------------------------------------------------- indices
def _tone(f: pd.DataFrame, months: pd.PeriodIndex, cfg: dict, by: str | None, seasonal: bool,
          fallback: pd.Series | None = None) -> pd.DataFrame:
    ic = cfg["index"]
    f = f.copy()
    if seasonal:
        f["tone_used"] = ix.seasonal_adjust(f, months, by, ic["seasonal_window"], ic["seasonal_min_filings"],
                                            fallback=fallback)
    else:
        f["tone_used"] = (f["n_pos"] - f["n_neg"]) / f["n_words"]
    return ix.drop_unadjusted(f)


def industry_indices(filings: pd.DataFrame, months: pd.PeriodIndex, cfg: dict, weight: str | None = None,
                     seasonal: bool = True) -> dict[str, pd.DataFrame]:
    """Industry tone indices (form-type adjusted within industry, market gap as fallback), the approved detrended
    predictor z and the recursively standardised level (robustness). Columns 1..48 (SRAF FFInd); an industry
    with no filings left (for example after the SIC exclusion) is all-NaN and drops out downstream."""
    ic = cfg["index"]
    f = filings[filings["ffind"].between(1, 48)]
    mkt_gap = ix.form_gap(f, months, None, ic["seasonal_window"], ic["seasonal_min_filings"])["all"] if seasonal else None
    f = _tone(f, months, cfg, "ffind", seasonal, mkt_gap)
    lv = ix.pooled_ma(f, months, ic["ma_months"], "tone_used", by="ffind", weight=weight,
                      min_count=ic["industry_min_filings"]).reindex(columns=range(1, 49))
    start = cfg["extension"]["index_start"]
    lv = lv.loc[start:]
    z = ix.detrend(lv, ic["detrend_months"], ic["detrend_min_sd_obs"], ic["detrend_min_obs"])
    level = ix.standardise_expanding(lv, start, ic["detrend_min_sd_obs"])
    return {"level": lv, "z": z, "z_level": level}


def market_index(filings: pd.DataFrame, months: pd.PeriodIndex, cfg: dict, weight: str | None = None,
                 seasonal: bool = True) -> dict[str, pd.Series]:
    """Long-sample market index (FF48 ex financials and utilities), form-type adjusted; detrended and level."""
    ic = cfg["index"]
    m = filings[~filings["ffind"].isin(cfg["data"]["exclude_ffind_market"])]
    m = _tone(m, months, cfg, None, seasonal)
    start = cfg["extension"]["index_start"]
    lv = ix.pooled_ma(m, months, ic["ma_months"], "tone_used", weight=weight)["all"].loc[start:]
    return {"level": lv, "z": ix.detrend(lv, ic["detrend_months"], ic["detrend_min_sd_obs"], ic["detrend_min_obs"]),
            "z_level": ix.standardise_expanding(lv, start, ic["detrend_min_sd_obs"])}


def phase2_filings(filings: pd.DataFrame, counts: pd.DataFrame | None, cfg: dict, base: str) -> pd.DataFrame:
    """Filings for every Phase 2/3 index: operating filers (valid SIC, not 9990-9999, SRAF dictionary words >=
    operating_min_words), approved forms, header SIC outside phase2.exclude_sic (paper: no financial or utility
    firms). With a text base other than SRAF summary counts, n_words / n_pos / n_neg are replaced by our counts of
    that section and dictionary (filings without such counts are dropped)."""
    text, dic, forms, uni = base.split("|")
    f = filings.copy()
    sic = f["sic"]
    keep = (sic > 0) & ~sic.between(9990, 9999) & (f["n_words"] >= cfg["fidelity_variants"]["operating_min_words"])
    for lo, hi in cfg["phase2"]["exclude_sic"]:
        keep &= ~sic.between(lo, hi)
    if forms == "without_sb":
        keep &= ~f["form"].isin(("10KSB", "10KSB40", "10QSB"))
    f = f[keep]
    if text != "sraf_summary":
        c = counts.drop(columns=[x for x in ("date", "cik", "form") if x in counts.columns]).drop_duplicates("acc")
        d = "cur" if dic == "current" else "11"
        c = c[["acc", f"{text}_words", f"{text}_pos_{d}", f"{text}_neg_{d}"]]
        c.columns = ["acc", "t_words", "t_pos", "t_neg"]
        f = f.merge(c, on="acc", how="inner")
        f = f[f["t_words"] > 0].assign(sraf_words=lambda d: d["n_words"])
        f = f.assign(n_words=f["t_words"], n_pos=f["t_pos"], n_neg=f["t_neg"]).drop(columns=["t_words", "t_pos", "t_neg"])
    return f.reset_index(drop=True)


# ---------------------------------------------------------------- panel forecasts (criterion a)
def panel_oos(R: pd.DataFrame, Z: pd.DataFrame, train_start: str, first_target: str, last_target: str) -> pd.DataFrame:
    """Pre-registered forecast for industry i formed at t: its expanding historical mean (returns train_start..t)
    plus the pooled within-industry OLS slope (pairs (z_{i,s}, r_{i,s+1}) with s+1 <= t, industry intercepts)
    times z_{i,t}. Benchmark: the same historical mean. R: excess returns indexed by return month; Z: predictor
    indexed by formation month; columns = industries. Returns long frame (t, industry, y, f_model, f_bench, slope)."""
    R, Z = R.sort_index(), Z.reindex(columns=R.columns)
    Rn = R.shift(-1)                                                     # Rn.loc[s] = r_{s+1}
    t0, t1 = pd.Period(first_target, "M") - 1, pd.Period(last_target, "M") - 1
    out = []
    for t in pd.period_range(t0, t1, freq="M"):
        ztr = Z.loc[train_start:str(t - 1)]
        ytr = Rn.loc[ztr.index]
        ok = ztr.notna() & ytr.notna()
        zc, yc = ztr.where(ok), ytr.where(ok)
        zd, yd = zc - zc.mean(), yc - yc.mean()
        den = float((zd ** 2).sum().sum())
        b = float((zd * yd).sum().sum()) / den if den > 0 else np.nan
        hist = R.loc[str(pd.Period(train_start, "M") + 1):str(t)].mean()  # historical mean through month t
        if t not in Z.index or t + 1 not in R.index:
            continue
        zt, y = Z.loc[t], R.loc[t + 1]
        for i in R.columns:
            if np.isfinite(zt[i]) and np.isfinite(y[i]) and np.isfinite(hist[i]) and np.isfinite(b):
                out.append((t, i, y[i], hist[i] + b * zt[i], hist[i], b))
    fc = pd.DataFrame(out, columns=["t", "industry", "y", "f_model", "f_bench", "slope"])
    fc["t"] = pd.PeriodIndex(fc["t"], freq="M")
    return fc


def pooled_r2_os(fc: pd.DataFrame) -> float:
    return float(1 - ((fc["y"] - fc["f_model"]) ** 2).sum() / ((fc["y"] - fc["f_bench"]) ** 2).sum())


def panel_clark_west(fc: pd.DataFrame, nw_lags: int) -> dict:
    """Monthly cross-sectional mean of the Clark-West differential, Newey-West t, one-sided p (upper tail)."""
    f = (fc["y"] - fc["f_bench"]) ** 2 - ((fc["y"] - fc["f_model"]) ** 2 - (fc["f_bench"] - fc["f_model"]) ** 2)
    m = f.groupby(fc["t"]).mean()
    fit = sm.OLS(m.values, np.ones(len(m))).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    t = float(fit.tvalues[0])
    return {"cw": t, "cw_p": float(1 - stats.norm.cdf(t)), "n_months": len(m)}


def pooled_slope(R: pd.DataFrame, Z: pd.DataFrame, start: str, end: str) -> dict:
    """Full-sample pooled predictive regression r_{i,t+1} = a_i + b z_{i,t}, standard errors clustered by month."""
    Rn = R.shift(-1)
    zz = Z.loc[start:end].stack().rename("z")
    yy = Rn.loc[start:end].stack().rename("y")
    d = pd.concat([yy, zz], axis=1).dropna().reset_index()
    d.columns = ["t", "industry", "y", "z"]
    d["yd"] = d["y"] - d.groupby("industry")["y"].transform("mean")
    d["zd"] = d["z"] - d.groupby("industry")["z"].transform("mean")
    groups = pd.factorize(d["t"])[0]
    fit = sm.OLS(d["yd"].values, d[["zd"]].values).fit(cov_type="cluster", cov_kwds={"groups": groups})
    k = d["industry"].nunique()                                     # degrees-of-freedom correction for the FE
    se = float(fit.bse[0]) * np.sqrt((len(d) - 1) / max(len(d) - 1 - k, 1))
    return {"beta": float(fit.params[0]), "t_cluster": float(fit.params[0]) / se, "n": len(d),
            "n_months": int(d["t"].nunique()), "n_industries": k}


# ---------------------------------------------------------------- industry rotation (criterion b)
def rotation_weights(Z: pd.DataFrame, q: float) -> pd.DataFrame:
    """At the end of t: long the bottom quintile, short the top quintile of industries with a predictor value,
    equal weights within legs (each leg sums to one in absolute value). Leg size = round(q * N_t)."""
    W = pd.DataFrame(0.0, index=Z.index, columns=Z.columns)
    for t, z in Z.iterrows():
        z = z.dropna()
        k = int(round(q * len(z)))
        if k < 1:
            W.loc[t] = np.nan
            continue
        order = z.sort_values(kind="mergesort").index
        W.loc[t, order[:k]] = 1.0 / k
        W.loc[t, order[-k:]] = -1.0 / k
    return W


def rotation_returns(W: pd.DataFrame, R: pd.DataFrame, first_target: str, last_target: str,
                     cost_bp: float) -> pd.DataFrame:
    """Weights formed at t (W indexed by formation month) earn industry returns of t+1 (R in percent, raw).
    Turnover = sum |w_t - w_{t-1} drifted|, drifted weights renormalised within each leg; the first month pays
    for setting up both legs (turnover 2). Returns indexed by return month: gross, turnover, net (percent)."""
    t0, t1 = pd.Period(first_target, "M") - 1, pd.Period(last_target, "M") - 1
    rows, prev = [], None
    for t in pd.period_range(t0, t1, freq="M"):
        w = W.loc[t].fillna(0.0)
        r = R.loc[t + 1].reindex(w.index)
        live = w[w != 0]
        if r[live.index].isna().any():
            raise ValueError(f"Missing return for a held industry in {t + 1}")
        gross = float((w * r.fillna(0.0)).sum())
        if prev is None:
            turn = float(w.abs().sum())
        else:
            wp, rp = prev
            g = wp * (1 + rp.fillna(0.0) / 100)
            drift = pd.Series(0.0, index=w.index)
            for sgn in (1, -1):
                leg = g[np.sign(wp) == sgn]
                if len(leg) and leg.abs().sum() > 0:
                    drift[leg.index] = sgn * leg.abs() / leg.abs().sum()
            turn = float((w - drift).abs().sum())
        rows.append((t + 1, gross, turn, gross - cost_bp / 100 * turn))
        prev = (w, r)
    out = pd.DataFrame(rows, columns=["m", "gross", "turnover", "net"]).set_index("m")
    out.index = pd.PeriodIndex(out.index, freq="M")
    return out


def max_drawdown(r_pct: pd.Series) -> float:
    w = (1 + r_pct / 100).cumprod()
    return float((w / w.cummax() - 1).min())


def alpha_test(r_pct: pd.Series, F: pd.DataFrame, factors: list[str], nw_lags: int, reps: int, mean_block: float,
               seed: int) -> dict:
    """Alpha against `factors` with Newey-West t, and a one-sided stationary-bootstrap p-value for H0: alpha <= 0
    (rows of returns and factors resampled jointly; p = share of centred bootstrap alphas >= the estimate)."""
    d = pd.concat([r_pct.rename("y"), F[factors]], axis=1).dropna()
    X = sm.add_constant(d[factors].values)
    fit = sm.OLS(d["y"].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    a = float(fit.params[0])
    rng = np.random.default_rng(seed)
    y, n = d["y"].values, len(d)
    boot = np.empty(reps)
    for b in range(reps):
        i = bs.stationary_indices(n, mean_block, rng)
        boot[b] = np.linalg.lstsq(X[i], y[i], rcond=None)[0][0]
    return {"alpha": a, "t_nw": float(fit.tvalues[0]), "p_boot": float(np.mean(boot - a >= a)),
            "ci_lo": float(np.quantile(boot, 0.05)), "ci_hi": float(np.quantile(boot, 0.95)), "n": n,
            "betas": dict(zip(factors, map(float, fit.params[1:])))}


def sharpe_ci(r_pct: pd.Series, reps: int, mean_block: float, seed: int, level: float = 0.90) -> dict:
    """Monthly Sharpe ratio with a stationary-bootstrap percentile interval."""
    x = r_pct.dropna().values
    rng = np.random.default_rng(seed)
    s = np.empty(reps)
    for b in range(reps):
        i = bs.stationary_indices(len(x), mean_block, rng)
        s[b] = x[i].mean() / x[i].std(ddof=1)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return {"sharpe": float(x.mean() / x.std(ddof=1)), "ci_lo": float(np.quantile(s, lo)),
            "ci_hi": float(np.quantile(s, hi))}
