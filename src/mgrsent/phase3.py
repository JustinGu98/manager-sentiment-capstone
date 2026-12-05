"""Phase 3: economic value and robustness.

Market timing (CER gain, Sharpe, drawdown, turnover, costs) for every market-level forecast; industry rotation
(Sharpe, FF alphas, drawdown, turnover, costs, from phase2.evaluate); subperiods and recession/expansion splits;
robustness variants (text base, weighting, 10-K only, unadjusted, level predictor). Stationary-bootstrap
intervals throughout (mean block and replications from config); Bonferroni where several models are compared.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bootstrap as bs
from . import panel as pn
from . import predict as pr
from . import timing as tm


def _ci(stat, arrays: list[np.ndarray], reps: int, block: float, seed: int, level: float) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    v = np.empty(reps)
    for b in range(reps):
        i = bs.stationary_indices(n, block, rng)
        v[b] = stat(*[a[i] for a in arrays])
    return float(np.quantile(v, (1 - level) / 2)), float(np.quantile(v, 1 - (1 - level) / 2))


def timing_table(fcs: dict[str, pd.DataFrame], rm: pd.Series, rf: pd.Series, cfg: dict) -> pd.DataFrame:
    """Per forecast and cost level: CER gain over the historical-mean strategy (annualised %, bootstrap CI),
    Sharpe of the timing portfolio (monthly, CI) and of the benchmark, max drawdown, mean turnover, mean weight."""
    tc, bc, sc = cfg["timing"], cfg["bootstrap"], cfg["success_criteria"]
    g, lvl = tc["gamma"], sc["bootstrap_ci_level"]
    rows = []
    for name, fc in fcs.items():
        for c in sorted({0, cfg["costs"]["main_bp"], *cfg["costs"]["robustness_bp"]}):
            pm = tm.allocate(fc["f_model"], rm, rf, g, tc["w_min"], tc["w_max"], tc["var_window"], c)
            pb = tm.allocate(fc["f_bench"], rm, rf, g, tc["w_min"], tc["w_max"], tc["var_window"], c)
            a, b = pm["rp"].values, pb["rp"].values
            cer = lambda x, y: 1200 * ((x.mean() - 0.5 * g * x.var(ddof=1)) - (y.mean() - 0.5 * g * y.var(ddof=1)))
            shp = lambda x: x.mean() / x.std(ddof=1)
            lo, hi = _ci(cer, [a, b], bc["reps"], bc["mean_block"], cfg["seed"], lvl)
            ex = pm["rp_excess"].values
            slo, shi = _ci(shp, [ex], bc["reps"], bc["mean_block"], cfg["seed"], lvl)
            rows.append({"forecast": name, "cost_bp": c, "n": len(pm), "cer_gain": cer(a, b), "cer_lo": lo,
                         "cer_hi": hi, "sharpe": shp(ex), "sharpe_lo": slo, "sharpe_hi": shi,
                         "sharpe_bench": shp(pb["rp_excess"].values),
                         "maxdd": pn.max_drawdown(100 * pm["rp"]), "maxdd_bench": pn.max_drawdown(100 * pb["rp"]),
                         "turnover": float(pm["turnover"].mean()), "w_mean": float(pm["w"].mean())})
    return pd.DataFrame(rows)


def constant_weight_diagnostic(fc: pd.DataFrame, rm: pd.Series, rf: pd.Series, cfg: dict) -> pd.DataFrame:
    """POST HOC, not pre-registered (requested 2026-12-05 after the Phase 3 summary). Is the timing gain of a
    forecast (the kitchen-sink OLS) more than its average equity exposure? Compares the forecast's timing strategy
    with a strategy that holds the forecast strategy's average equity weight over the whole window (an ex post
    weight, so not implementable) in every month, with the same costs (per unit of change from the drifted
    weight). CER differences annualised in percent, paired stationary-bootstrap intervals."""
    tc, bc, sc = cfg["timing"], cfg["bootstrap"], cfg["success_criteria"]
    g, lvl = tc["gamma"], sc["bootstrap_ci_level"]
    w = tm.weights(fc["f_model"], rm, g, tc["w_min"], tc["w_max"], tc["var_window"])
    wb = tm.weights(fc["f_bench"], rm, g, tc["w_min"], tc["w_max"], tc["var_window"])
    wbar = float(w.mean())
    const = pd.Series(wbar, index=w.index)
    cer = lambda x, y: 1200 * ((x.mean() - 0.5 * g * x.var(ddof=1)) - (y.mean() - 0.5 * g * y.var(ddof=1)))
    shp = lambda x: float(x.mean() / x.std(ddof=1))
    rows = []
    for c in sorted({0, cfg["costs"]["main_bp"], *cfg["costs"]["robustness_bp"]}):
        pm, pc, pb = tm.hold(w, rm, rf, c), tm.hold(const, rm, rf, c), tm.hold(wb, rm, rf, c)
        a, k, b = pm["rp"].values, pc["rp"].values, pb["rp"].values
        lo, hi = _ci(cer, [a, k], bc["reps"], bc["mean_block"], cfg["seed"], lvl)
        klo, khi = _ci(cer, [k, b], bc["reps"], bc["mean_block"], cfg["seed"], lvl)
        rows.append({"cost_bp": c, "n": len(pm), "w_const": wbar,
                     "cer_forecast_minus_const": cer(a, k), "cer_fc_lo": lo, "cer_fc_hi": hi,
                     "cer_const_minus_hist_mean": cer(k, b), "cer_const_lo": klo, "cer_const_hi": khi,
                     "cer_forecast_minus_hist_mean": cer(a, b),
                     "sharpe_forecast": shp(pm["rp_excess"]), "sharpe_const": shp(pc["rp_excess"]),
                     "sharpe_hist_mean": shp(pb["rp_excess"]),
                     "maxdd_forecast": pn.max_drawdown(100 * pm["rp"]), "maxdd_const": pn.max_drawdown(100 * pc["rp"]),
                     "turnover_forecast": float(pm["turnover"].mean()), "turnover_const": float(pc["turnover"].mean()),
                     "w_hist_mean": float(wb.mean())})
    return pd.DataFrame(rows)


def _periods(cfg: dict) -> list[tuple[str, str, str]]:
    ex = cfg["extension"]
    labels = {0: "before 2008", 1: "2008 to 2014", 2: "2015 onward", 3: "2020 onward"}
    return [("full", ex["oos_start"], ex["oos_end"])] + [(labels.get(i, f"{a} to {b}"), a, b)
                                                         for i, (a, b) in enumerate(ex["subperiods"])]


def subperiods(market_fc: pd.DataFrame, panel_fc: pd.DataFrame, rot: pd.DataFrame, fac: pd.DataFrame,
               rm: pd.Series, rf: pd.Series, cfg: dict) -> pd.DataFrame:
    """Market R2_OS / Clark-West / CER gain, panel R2_OS / Clark-West, rotation Sharpe / FF5+UMD alpha / drawdown,
    by subperiod of the target (return) month. Subperiod alphas use Newey-West t only (no bootstrap)."""
    tc, nw = cfg["timing"], cfg["success_criteria"]["nw_lags"]
    rows = []
    for lab, a, b in _periods(cfg):
        A, B = pd.Period(a, "M"), pd.Period(b, "M")
        mf = market_fc[(market_fc.index + 1 >= A) & (market_fc.index + 1 <= B)]
        pf = panel_fc[(panel_fc["t"] + 1 >= A) & (panel_fc["t"] + 1 <= B)]
        rr = rot.loc[a:b]
        st = tm.timing_stats(mf, rm, rf, tc["gamma"], tc["w_min"], tc["w_max"], tc["var_window"], cfg["costs"]["main_bp"])
        al = pn.alpha_test(rr["net"], fac, cfg["extension"]["factor_model"], nw, 1, 6, 0)
        cwm, pm_ = pr.clark_west(mf)
        cwp = pn.panel_clark_west(pf, nw)
        rows.append({"period": lab, "start": a, "end": b, "n_months": len(mf), "market_r2os": pr.r2_os(mf),
                     "market_cw": cwm, "market_cw_p": pm_, "market_cer_gain": st["cer_gain"],
                     "panel_r2os": pn.pooled_r2_os(pf), "panel_cw": cwp["cw"], "panel_cw_p": cwp["cw_p"],
                     "rot_sharpe": float(rr["net"].mean() / rr["net"].std()), "rot_alpha": al["alpha"],
                     "rot_alpha_t": al["t_nw"], "rot_maxdd": pn.max_drawdown(rr["net"])})
    return pd.DataFrame(rows)


def regimes(market_fc: pd.DataFrame, panel_fc: pd.DataFrame, rot: pd.DataFrame, rec: pd.Series) -> pd.DataFrame:
    """Recession (NBER, Baker-Wurgler file) versus expansion, by target month."""
    rows = []
    for lab, v in (("recession", 1), ("expansion", 0)):
        mm = rec.reindex(market_fc.index + 1).values == v
        pm = rec.reindex(panel_fc["t"] + 1).values == v
        rr = rot["net"][rec.reindex(rot.index).values == v]
        rows.append({"regime": lab, "n_months": int(mm.sum()), "market_r2os": pr.r2_os(market_fc, mm),
                     "panel_r2os": pn.pooled_r2_os(panel_fc[pm]), "rot_mean": float(rr.mean()),
                     "rot_sharpe": float(rr.mean() / rr.std()) if len(rr) > 2 else np.nan})
    return pd.DataFrame(rows)


def robustness_row(name: str, ev: dict, cfg: dict) -> dict:
    """One line per variant: market R2_OS / CW / CER gain; panel R2_OS / CW; rotation net Sharpe / alpha / p."""
    m = ev["market"][ev["market"].pred == "detrended"].iloc[0]
    p = ev["panel"][ev["panel"].pred == "detrended"].iloc[0]
    r = ev["rotation"][(ev["rotation"].pred == "detrended") & (ev["rotation"].cost_bp == cfg["costs"]["main_bp"])].iloc[0]
    return {"variant": name, "market_r2os": m["r2os"], "market_cw": m["cw"], "market_cw_p": m["cw_p"],
            "market_cer": m[f"cer_{cfg['costs']['main_bp']}"], "panel_r2os": p["r2os"], "panel_cw": p["cw"],
            "panel_cw_p": p["cw_p"], "panel_slope": p["slope_full"], "n_industries": p["n_industries"],
            "rot_sharpe": r["sharpe"], "rot_alpha": r["alpha_ff5m"], "rot_alpha_p": r["alpha_ff5m_p"],
            "rot_turnover": r["turnover"]}


def level_row(ev: dict, cfg: dict) -> dict:
    m = ev["market"][ev["market"].pred == "level"].iloc[0]
    p = ev["panel"][ev["panel"].pred == "level"].iloc[0]
    r = ev["rotation"][(ev["rotation"].pred == "level") & (ev["rotation"].cost_bp == cfg["costs"]["main_bp"])].iloc[0]
    return {"variant": "level predictor (paper), recursively standardised", "market_r2os": m["r2os"],
            "market_cw": m["cw"], "market_cw_p": m["cw_p"], "market_cer": m[f"cer_{cfg['costs']['main_bp']}"],
            "panel_r2os": p["r2os"], "panel_cw": p["cw"], "panel_cw_p": p["cw_p"], "panel_slope": p["slope_full"],
            "n_industries": p["n_industries"], "rot_sharpe": r["sharpe"], "rot_alpha": r["alpha_ff5m"],
            "rot_alpha_p": r["alpha_ff5m_p"], "rot_turnover": r["turnover"]}
