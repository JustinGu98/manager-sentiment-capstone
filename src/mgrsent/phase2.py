"""Phase 2 runner: long-sample market index, industry panel (criterion a), industry rotation (criterion b), ML
forecast combinations and the language-model index. Called by run_all.py only with --phase2.

`evaluate` runs the same tests for the main specification and for every robustness variant (Phase 3), so a
variant differs from the main run only in the filings or index options it is given.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import ml
from . import panel as pn
from . import predict as pr
from . import timing as tm

log = logging.getLogger(__name__)
GW = ["dp", "dy", "ep", "de", "svar", "bm", "ntis", "tbl", "lty", "ltr", "tms", "dfy", "dfr", "infl"]


def months_of(cfg: dict) -> pd.PeriodIndex:
    return pd.period_range("1994-01", cfg["data"]["last_filing_month"], freq="M")


def market_tests(x: pd.Series, rm: pd.Series, rf: pd.Series, cfg: dict) -> tuple[dict, pd.DataFrame]:
    ex, tc = cfg["extension"], cfg["timing"]
    fc = pr.oos_forecasts(rm, x, 1, ex["index_start"], ex["oos_start"], ex["oos_end"])
    cw, p = pr.clark_west(fc)
    row = {"n": len(fc), "r2os": pr.r2_os(fc), "cw": cw, "cw_p": p}
    for c in [cfg["costs"]["main_bp"]] + cfg["costs"]["robustness_bp"]:
        st = tm.timing_stats(fc, rm, rf, tc["gamma"], tc["w_min"], tc["w_max"], tc["var_window"], c)
        row.update({f"cer_{c}": st["cer_gain"], f"sharpe_{c}": st["sharpe"], f"sharpe_bench_{c}": st["sharpe_bench"],
                    f"turnover_{c}": st["turnover"]})
    return row, fc


def evaluate(fil: pd.DataFrame, ff48: pd.DataFrame, fac: pd.DataFrame, cfg: dict, weight: str | None = None,
             seasonal: bool = True, reps: int | None = None, costs: list[int] | None = None) -> dict:
    """Market, panel and rotation tests for one set of filings and index options."""
    ex, sc, bc = cfg["extension"], cfg["success_criteria"], cfg["bootstrap"]
    reps = reps or bc["reps"]
    seed, nw, a, b, ts = cfg["seed"], sc["nw_lags"], ex["oos_start"], ex["oos_end"], ex["index_start"]
    rm, rf = fac["Mkt-RF"], fac["RF"]
    months = months_of(cfg)
    out: dict = {}

    M = pn.market_index(fil, months, cfg, weight, seasonal)
    out["market_index"] = pd.DataFrame(M)
    mk = []
    for name, x in (("detrended", M["z"]), ("level", M["z_level"])):
        row, fc = market_tests(x, rm, rf, cfg)
        mk.append({"pred": name, **row})
        out[f"market_fc_{name}"] = fc
    out["market"] = pd.DataFrame(mk)

    I = pn.industry_indices(fil, months, cfg, weight, seasonal)
    out["industry_index"] = I
    R = ff48.sub(rf, axis=0).loc[:, range(1, 49)]
    live = I["z"].loc[a:].notna().any()
    out["industries"] = {"with_index": int(live.sum()), "dropped": [int(i) for i in live.index[~live]],
                         "median_per_month": float(I["z"].loc[str(pd.Period(a, "M") - 1):].notna().sum(axis=1).median())}
    pres = []
    for name, Z in (("detrended", I["z"]), ("level", I["z_level"])):
        fc = pn.panel_oos(R, Z, ts, a, b)
        cwp = pn.panel_clark_west(fc, nw)
        sl = pn.pooled_slope(R, Z, ts, cfg["data"]["last_filing_month"])
        pres.append({"pred": name, "n": len(fc), "r2os": pn.pooled_r2_os(fc), **cwp,
                     "slope_full": sl["beta"], "slope_t_cluster": sl["t_cluster"], "slope_n": sl["n"],
                     "n_industries": sl["n_industries"], "slope_oos_last": float(fc["slope"].iloc[-1]),
                     "slope_oos_neg_share": float((fc["slope"] < 0).mean())})
        out[f"panel_fc_{name}"] = fc
    out["panel"] = pd.DataFrame(pres)

    rot, rows = {}, []
    for name, Z in (("detrended", I["z"]), ("level", I["z_level"])):
        W = pn.rotation_weights(Z, ex["rotation_quantile"])
        out[f"rotation_weights_{name}"] = W
        for c in costs or ([cfg["costs"]["main_bp"]] + cfg["costs"]["robustness_bp"]):
            rr = pn.rotation_returns(W, ff48.loc[:, range(1, 49)], a, b, c)
            rot[(name, c)] = rr
            net = rr["net"]
            a5 = pn.alpha_test(net, fac, ex["factor_model"], nw, reps, bc["mean_block"], seed)
            a3 = pn.alpha_test(net, fac, ex["factor_model_robust"], nw, reps, bc["mean_block"], seed)
            sh = pn.sharpe_ci(net, reps, bc["mean_block"], seed, sc["bootstrap_ci_level"])
            rows.append({"pred": name, "cost_bp": c, "n": len(net), "mean": float(net.mean()),
                         "sharpe": sh["sharpe"], "sharpe_ann": sh["sharpe"] * np.sqrt(12), "sharpe_lo": sh["ci_lo"],
                         "sharpe_hi": sh["ci_hi"], "alpha_ff5m": a5["alpha"], "alpha_ff5m_t": a5["t_nw"],
                         "alpha_ff5m_p": a5["p_boot"], "alpha_ff5m_lo": a5["ci_lo"], "alpha_ff5m_hi": a5["ci_hi"],
                         "alpha_ff3m": a3["alpha"], "alpha_ff3m_t": a3["t_nw"], "alpha_ff3m_p": a3["p_boot"],
                         "maxdd": pn.max_drawdown(net), "turnover": float(rr["turnover"].mean()),
                         **{f"beta_{k}": v for k, v in a5["betas"].items()}})
    out["rotation"], out["rotation_returns"] = pd.DataFrame(rows), rot
    return out


def criteria(ev: dict, cfg: dict) -> tuple[dict, dict]:
    sc, ex = cfg["success_criteria"], cfg["extension"]
    m = ev["panel"][ev["panel"].pred == "detrended"].iloc[0]
    ca = {"r2os": float(m["r2os"]), "cw": float(m["cw"]), "cw_p": float(m["cw_p"]),
          "slope_full": float(m["slope_full"]), "slope_t_cluster": float(m["slope_t_cluster"]),
          "threshold_p": sc["alpha_primary"],
          "met": bool(m["r2os"] > 0 and m["cw_p"] < sc["alpha_primary"] and m["slope_full"] < 0),
          "n": int(m["n"]), "n_months": int(m["n_months"]), "n_industries": int(m["n_industries"]),
          "window": f"{ex['oos_start']} to {ex['oos_end']}"}
    g = ev["rotation"][(ev["rotation"].pred == "detrended") & (ev["rotation"].cost_bp == cfg["costs"]["main_bp"])].iloc[0]
    cb = {"sharpe_net": float(g["sharpe"]), "alpha_net": float(g["alpha_ff5m"]), "alpha_t_nw": float(g["alpha_ff5m_t"]),
          "alpha_p_boot": float(g["alpha_ff5m_p"]), "threshold_p": sc["alpha_economic"], "cost_bp": cfg["costs"]["main_bp"],
          "met": bool(g["sharpe"] > 0 and g["alpha_ff5m"] > 0 and g["alpha_ff5m_p"] <= sc["alpha_economic"]),
          "n": int(g["n"]), "window": f"{ex['oos_start']} to {ex['oos_end']}"}
    return ca, cb


def run_ml(z: pd.Series, gw: pd.DataFrame, rm: pd.Series, cfg: dict, n_jobs: int = -1,
           models: list[str] | None = None) -> dict:
    """ML forecast combinations at the market level: sentiment (detrended, as configured) + 14 GW predictors."""
    mc, ex = cfg["ml"], cfg["extension"]
    X = pd.concat([z.rename("sentiment"), gw[GW]], axis=1).loc[ex["index_start"]:]
    X = X[[c for c in mc["features"] if c in X.columns]]
    models = models or mc["models"]
    rows, fcs, tun, shp = [], {}, {}, {}
    for mod in models:
        grid = ml.expand_grid(mc["grids"].get(mod, {}))
        wf = ml.walk_forward(rm, X, mod, grid, ex["index_start"], ex["oos_start"], ex["oos_end"], mc, cfg["seed"],
                             shap_values=True, n_jobs=n_jobs)
        fc = wf["forecasts"]
        cw, p = pr.clark_west(fc)
        rows.append({"model": mod, "n": len(fc), "r2os": pr.r2_os(fc), "cw": cw, "cw_p": p,
                     "bonferroni_p": min(1.0, p * len(models)),
                     "n_retunes": len(wf["tuning"]),
                     "edge_share": float((wf["tuning"]["edge"] != "").mean()) if len(wf["tuning"]) else np.nan,
                     "fits": int(wf["tuning"]["cv_fits"].sum()) + len(fc) if len(wf["tuning"]) else len(fc),
                     "fits_not_converged": (int(wf["tuning"]["cv_not_converged"].sum()) if len(wf["tuning"]) else 0)
                                           + wf["monthly_not_converged"]})
        fcs[mod], tun[mod], shp[mod] = fc, wf["tuning"], wf["shap"]
        log.info("ML %s: R2_OS %.4f, CW %.2f", mod, rows[-1]["r2os"], cw)
    comb = pr.combination(list(fcs.values()))
    cw, p = pr.clark_west(comb)
    rows.append({"model": "combination", "n": len(comb), "r2os": pr.r2_os(comb), "cw": cw, "cw_p": p,
                 "bonferroni_p": np.nan, "n_retunes": np.nan, "edge_share": np.nan})
    fcs["combination"] = comb
    return {"table": pd.DataFrame(rows), "forecasts": fcs, "tuning": tun, "shap": shp}


# ---------------------------------------------------------------- language-model index (market level)
def lm_indices(docs: pd.DataFrame, cfg: dict, prefix: bool = False) -> dict[str, pd.DataFrame]:
    """Monthly indices from the MD&A sample, same construction as the main index (pooled 4-month mean, form-type
    adjustment, detrending): FinBERT tone and LM-dictionary tone of the same MD&A, and main-document tone of the
    same filings. docs: acc, ym, is_10k, finbert_tone, lm_tone, main_tone."""
    from . import index as ix
    ic = cfg["index"]
    months = months_of(cfg)
    start = cfg["extension"]["index_start"]
    lv, z = {}, {}
    for col in ("finbert_tone", "lm_tone", "main_tone"):
        d = docs[docs[col].notna()].copy()
        # express each tone as pos/neg/words columns so the common seasonal adjustment applies unchanged
        d = d.assign(n_words=1.0, n_pos=d[col], n_neg=0.0)
        if prefix:       # pre-correction behaviour, only to report the correction (lm_correction)
            d["tone_used"] = ix.seasonal_adjust_prefix(d, months, ic["seasonal_window"], ic["seasonal_min_filings"])
        else:
            d["tone_used"] = ix.seasonal_adjust(d, months, None, ic["seasonal_window"], ic["seasonal_min_filings"])
            d = ix.drop_unadjusted(d)
        s = ix.pooled_ma(d, months, ic["ma_months"], "tone_used")["all"].loc[start:]
        lv[col], z[col] = s, ix.detrend(s, ic["detrend_months"], ic["detrend_min_sd_obs"], ic["detrend_min_obs"])
    return {"level": pd.DataFrame(lv), "z": pd.DataFrame(z)}


def lm_correction(docs: pd.DataFrame, rm: pd.Series, rf: pd.Series, cfg: dict) -> pd.DataFrame:
    """Effect of the seasonal-adjustment correction (2026-12-05) on the MD&A-sample indices: out-of-sample tests
    before and after, and the months whose index level changed."""
    rows = []
    new, old = lm_indices(docs, cfg), lm_indices(docs, cfg, prefix=True)
    for col in new["z"].columns:
        changed = (new["level"][col] - old["level"][col]).abs() > 1e-12
        for ver, L in (("before", old), ("after", new)):
            row, _ = market_tests(L["z"][col], rm, rf, cfg)
            rows.append({"index": col, "version": ver, "r2os": row["r2os"], "cw_p": row["cw_p"],
                         f"cer_{cfg['costs']['main_bp']}": row[f"cer_{cfg['costs']['main_bp']}"],
                         "months_changed": int(changed.sum()),
                         "first_changed": str(changed[changed].index.min()) if changed.any() else "",
                         "last_changed": str(changed[changed].index.max()) if changed.any() else ""})
    return pd.DataFrame(rows)


def diebold_mariano(fa: pd.DataFrame, fb: pd.DataFrame, nw_lags: int) -> dict:
    """DM test of equal MSFE (two-sided p), positive statistic = model a has the larger MSFE."""
    import statsmodels.api as sm
    from scipy import stats
    d = pd.concat([(fa["y"] - fa["f_model"]) ** 2, (fb["y"] - fb["f_model"]) ** 2], axis=1).dropna()
    diff = d.iloc[:, 0] - d.iloc[:, 1]
    fit = sm.OLS(diff.values, np.ones(len(diff))).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    t = float(fit.tvalues[0])
    return {"dm": t, "p_two_sided": float(2 * (1 - stats.norm.cdf(abs(t)))), "n": len(diff)}
