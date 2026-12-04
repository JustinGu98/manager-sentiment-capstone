"""Phase 2 runner: long-sample market index, industry panel (criterion a), industry rotation (criterion b), ML
forecast combinations. Called by run_all.py only with --phase2 (gated until the fidelity result is approved).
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


def run(filings: pd.DataFrame, ff48: pd.DataFrame, fac: pd.DataFrame, gw: pd.DataFrame, cfg: dict,
        n_jobs: int = -1, ml_models: list[str] | None = None) -> dict:
    ex, sc, tc, bc = cfg["extension"], cfg["success_criteria"], cfg["timing"], cfg["bootstrap"]
    seed, nw = cfg["seed"], sc["nw_lags"]
    months = pd.period_range("1994-01", cfg["data"]["last_filing_month"], freq="M")
    a, b, ts = ex["oos_start"], ex["oos_end"], ex["index_start"]
    rm, rf = fac["Mkt-RF"], fac["RF"]
    out: dict = {}

    # ------------------------------------------------ market level, long sample
    M = pn.market_index(filings, months, cfg)
    out["market_index"] = pd.DataFrame(M)
    mk = []
    for name, x in (("detrended", M["z"]), ("level", M["z_level"])):
        fc = pr.oos_forecasts(rm, x, 1, ts, a, b)
        cw, p = pr.clark_west(fc)
        row = {"pred": name, "n": len(fc), "r2os": pr.r2_os(fc), "cw": cw, "cw_p": p}
        for c in [cfg["costs"]["main_bp"]] + cfg["costs"]["robustness_bp"]:
            st = tm.timing_stats(fc, rm, rf, tc["gamma"], tc["w_min"], tc["w_max"], tc["var_window"], c)
            row.update({f"cer_{c}": st["cer_gain"], f"sharpe_{c}": st["sharpe"], f"sharpe_bench_{c}": st["sharpe_bench"],
                        f"turnover_{c}": st["turnover"]})
        mk.append(row)
        out[f"market_fc_{name}"] = fc
    out["market"] = pd.DataFrame(mk)

    # ------------------------------------------------ industry panel (criterion a)
    I = pn.industry_indices(filings, months, cfg)
    out["industry_index"] = I
    R = ff48.sub(rf, axis=0).loc[:, range(1, 49)]
    pres = []
    for name, Z in (("detrended", I["z"]), ("level", I["z_level"])):
        fc = pn.panel_oos(R, Z, ts, a, b)
        cwp = pn.panel_clark_west(fc, nw)
        sl = pn.pooled_slope(R, Z, ts, str(pd.Period(cfg["data"]["last_filing_month"], "M")))
        pres.append({"pred": name, "n": len(fc), "r2os": pn.pooled_r2_os(fc), **cwp,
                     "slope_full": sl["beta"], "slope_t_cluster": sl["t_cluster"], "slope_n": sl["n"],
                     "slope_oos_last": float(fc["slope"].iloc[-1]), "slope_oos_neg_share": float((fc["slope"] < 0).mean())})
        out[f"panel_fc_{name}"] = fc
    P = pd.DataFrame(pres)
    out["panel"] = P
    m = P[P.pred == "detrended"].iloc[0]
    out["criterion_a"] = {"r2os": float(m["r2os"]), "cw": float(m["cw"]), "cw_p": float(m["cw_p"]),
                          "slope_full": float(m["slope_full"]), "slope_t_cluster": float(m["slope_t_cluster"]),
                          "threshold_p": sc["alpha_primary"],
                          "met": bool(m["r2os"] > 0 and m["cw_p"] < sc["alpha_primary"] and m["slope_full"] < 0),
                          "n": int(m["n"]), "n_months": int(m["n_months"]), "window": f"{a} to {b}"}

    # ------------------------------------------------ industry rotation (criterion b)
    F = fac.copy()
    rot = {}
    for name, Z in (("detrended", I["z"]), ("level", I["z_level"])):
        W = pn.rotation_weights(Z, ex["rotation_quantile"])
        for c in [cfg["costs"]["main_bp"]] + cfg["costs"]["robustness_bp"]:
            rr = pn.rotation_returns(W, ff48.loc[:, range(1, 49)], a, b, c)
            rot[(name, c)] = rr
    rows = []
    for (name, c), rr in rot.items():
        net = rr["net"]
        a5 = pn.alpha_test(net, F, ex["factor_model"], nw, bc["reps"], bc["mean_block"], seed)
        a3 = pn.alpha_test(net, F, ex["factor_model_robust"], nw, bc["reps"], bc["mean_block"], seed)
        sh = pn.sharpe_ci(net, bc["reps"], bc["mean_block"], seed, sc["bootstrap_ci_level"])
        rows.append({"pred": name, "cost_bp": c, "n": len(net), "mean": float(net.mean()), "sharpe": sh["sharpe"],
                     "sharpe_ann": sh["sharpe"] * np.sqrt(12), "sharpe_lo": sh["ci_lo"], "sharpe_hi": sh["ci_hi"],
                     "alpha_ff5m": a5["alpha"], "alpha_ff5m_t": a5["t_nw"], "alpha_ff5m_p": a5["p_boot"],
                     "alpha_ff5m_lo": a5["ci_lo"], "alpha_ff5m_hi": a5["ci_hi"],
                     "alpha_ff3m": a3["alpha"], "alpha_ff3m_t": a3["t_nw"], "alpha_ff3m_p": a3["p_boot"],
                     "maxdd": pn.max_drawdown(net), "turnover": float(rr["turnover"].mean())})
    RT = pd.DataFrame(rows)
    out["rotation"], out["rotation_returns"] = RT, rot
    g = RT[(RT.pred == "detrended") & (RT.cost_bp == cfg["costs"]["main_bp"])].iloc[0]
    out["criterion_b"] = {"sharpe_net": float(g["sharpe"]), "alpha_net": float(g["alpha_ff5m"]),
                          "alpha_t_nw": float(g["alpha_ff5m_t"]), "alpha_p_boot": float(g["alpha_ff5m_p"]),
                          "threshold_p": sc["alpha_economic"], "cost_bp": cfg["costs"]["main_bp"],
                          "met": bool(g["sharpe"] > 0 and g["alpha_ff5m"] > 0 and g["alpha_ff5m_p"] <= sc["alpha_economic"]),
                          "n": int(g["n"]), "window": f"{a} to {b}"}

    # ------------------------------------------------ ML forecast combinations (market level)
    mc = cfg["ml"]
    X = pd.concat([M["z"].rename("sentiment"), gw[GW]], axis=1).loc[ts:]
    X = X[[c for c in mc["features"] if c in X.columns]]
    res_ml, tun, shp, rows = {}, {}, {}, []
    models = ml_models or mc["models"]
    for mod in models:
        grid = ml.expand_grid(mc["grids"].get(mod, {}))
        wf = ml.walk_forward(rm, X, mod, grid, ts, a, b, mc, seed, shap_values=True, n_jobs=n_jobs)
        fc = wf["forecasts"]
        cw, p = pr.clark_west(fc)
        rows.append({"model": mod, "n": len(fc), "r2os": pr.r2_os(fc), "cw": cw, "cw_p": p,
                     "bonferroni_p": min(1.0, p * len(models)),
                     "edge_share": float((wf["tuning"]["edge"] != "").mean()) if len(wf["tuning"]) else np.nan})
        res_ml[mod], tun[mod], shp[mod] = fc, wf["tuning"], wf["shap"]
    out["ml"], out["ml_forecasts"], out["ml_tuning"], out["ml_shap"] = pd.DataFrame(rows), res_ml, tun, shp
    return out
