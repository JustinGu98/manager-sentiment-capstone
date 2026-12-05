"""Phase 1: faithful replication of the market-level tests over the paper's window.

Step 1 (approved decision 8): the paper's tests with the authors' published manager sentiment index (JLMZ 2019
update). Step 2: the same tests with our filings-only index (S_FS) built from the SRAF 10X Summaries.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import index as ix
from . import predict as pr
from . import timing as tm

log = logging.getLogger(__name__)


def build_market_indices(filings: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Monthly filings-only tone indices (levels, not standardised), market level, ex financials and utilities.
    Main: all approved forms (10-K/10-Q incl. SB), net tone. Variants for fidelity rows and sensitivity."""
    months = pd.period_range("1994-01", cfg["data"]["last_filing_month"], freq="M")
    ma = cfg["index"]["ma_months"]
    mkt = filings[~filings["ffind"].isin(cfg["data"]["exclude_ffind_market"])]
    noSB = mkt[~mkt["form"].isin(["10KSB", "10KSB40", "10QSB"])]
    out = pd.DataFrame(index=months)
    out["fs"] = ix.pooled_ma(mkt, months, ma, "net")["all"]
    out["fsp"] = ix.pooled_ma(mkt, months, ma, "pos")["all"]
    out["fsn"] = ix.pooled_ma(mkt, months, ma, "neg")["all"]
    out["fs_noSB"] = ix.pooled_ma(noSB, months, ma, "net")["all"]
    out["fs_10k"] = ix.pooled_ma(mkt[mkt["is_10k"]], months, ma, "net")["all"]
    out["fs_all48"] = ix.pooled_ma(filings, months, ma, "net")["all"]
    out["fs_words"] = ix.pooled_ma(mkt, months, ma, "net", weight="n_words")["all"]
    # form-type seasonal adjustment (decided 2026-12-04, before any Phase 2 out-of-sample run)
    ic = cfg["index"]
    m2 = mkt.copy()
    m2["net_sa"] = ix.seasonal_adjust(m2, months, None, ic["seasonal_window"], ic["seasonal_min_filings"])
    out["fs_sa"] = ix.pooled_ma(m2, months, ma, "net_sa")["all"]
    out["form_gap"] = ix.form_gap(mkt, months, None, ic["seasonal_window"], ic["seasonal_min_filings"])["all"]
    s, n, c = ix.monthly_sums(mkt, months)
    out["n_filings"] = c["all"]
    out["n_filings_4m"] = c["all"].rolling(ma).sum()
    return out


def post_publication(r: pd.Series, jlmz: pd.Series, cfg: dict) -> dict:
    """Post hoc, not pre-registered (requested in the manuscript review, 2026-12-05): the authors' published
    index forecasting the market excess return after the paper's sample, from the month after the paper's
    in-sample end to the last month of the published index. Same method as the paper-window test: recursive
    univariate OLS from the first month of the published index, h = 1, against the historical mean."""
    rc = cfg["replication"]
    start, end = str(pd.Period(rc["is_end"], "M") + 1), rc["authors_index_window"][1]
    fc = pr.oos_forecasts(r, jlmz, 1, rc["authors_index_window"][0], start, end)
    cw, p = pr.clark_west(fc)
    return {"index": "authors' published index (2019 vintage)", "first_target": str(fc.index[0] + 1),
            "last_target": str(fc.index[-1] + 1), "n": len(fc), "r2os": pr.r2_os(fc), "cw": cw, "cw_p": p,
            "train_start": rc["authors_index_window"][0]}


def run(filings: pd.DataFrame, gw: pd.DataFrame, bw: pd.DataFrame, pls: pd.Series, jlmz: pd.Series,
        cfg: dict, fs_sel: pd.Series | None = None) -> dict:
    """`fs_sel`: the filings-only variant chosen by correlation with the authors' index (fidelity fix); its
    fidelity test is run once and reported as post hoc next to the pre-registered result for `fs`."""
    rc, tcfg = cfg["replication"], cfg["timing"]
    seed, B = cfg["seed"], rc["wild_bootstrap_reps"]
    r, rf = gw["mkt_sp"], gw["rf_gw"]
    rec = bw["recess"]
    I = build_market_indices(filings, cfg)
    a, b = rc["is_start"], rc["is_end"]
    ua, ub = rc["authors_index_window"]
    preds = {"ms": jlmz, "fs": I["fs"], "fsp": I["fsp"], "fsn": I["fsn"], "fs_noSB": I["fs_noSB"],
             "fs_10k": I["fs_10k"], "fs_all48": I["fs_all48"], "fs_words": I["fs_words"],
             "bw": bw["bw"], "hjtz": pls}
    if fs_sel is not None:
        I["fs_sel"] = fs_sel.reindex(I.index)
        preds["fs_sel"] = I["fs_sel"]
    main = [k for k in ("ms", "fs", "fs_sel") if k in preds]

    # ------------------------------------------------ in sample, paper window
    ins = []
    for k, x in preds.items():
        z = ix.standardise_full(x, a, b)
        hs = rc["horizons"] if k in main else [1]
        for h in hs:
            boot = B if k in main + ["bw", "hjtz"] else 0
            ins.append({"pred": k, "window": "paper", **pr.insample(r, z, h, a, b, boot_reps=boot, seed=seed)})
    # update-note window, authors' index and ours
    for k in main:
        z = ix.standardise_full(preds[k], ua, ub)
        for h in (1, 3, 6, 12):
            ins.append({"pred": k, "window": "update", **pr.insample(r, z, h, ua, ub)})
    ins = pd.DataFrame(ins)

    # ------------------------------------------------ regime R2 (Table 4B)
    reg = []
    for k in main:
        z = ix.standardise_full(preds[k], a, b)
        hi = (z > z.loc[a:b].median()).astype(int).shift(1)      # previous month above the full-sample median
        rr = pr.r2_by_regime(r, z, rec, a, b)
        rh = pr.r2_by_regime(r, z, hi, a, b)
        reg.append({"pred": k, "rec": rr["in"], "exp": rr["out"], "high": rh["in"], "low": rh["out"]})
    reg = pd.DataFrame(reg)

    # ------------------------------------------------ out of sample, paper window (h = 1)
    oos, fcs = [], {}
    for k, x in preds.items():
        fc = pr.oos_forecasts(r, x, 1, a, rc["oos_start"], rc["oos_end"])
        fcs[k] = fc
        recm = rec.reindex(fc.index + 1).values == 1
        cw, p = pr.clark_west(fc)
        cw6, p6 = pr.clark_west(fc, cfg["success_criteria"]["nw_lags"])
        row = {"pred": k, "window": "paper", "h": 1, "n": len(fc), "r2os": pr.r2_os(fc), "cw": cw, "cw_p": p,
               "cw_nw": cw6, "cw_nw_p": p6, "r2os_rec": pr.r2_os(fc, recm), "r2os_exp": pr.r2_os(fc, ~recm),
               "slope_last": fc["slope"].iloc[-1], "slope_neg_share": float((fc["slope"] < 0).mean())}
        for c in (0, 10, 50):
            st = tm.timing_stats(fc, r, rf, tcfg["gamma"], tcfg["w_min"], tcfg["w_max"], tcfg["var_window"], c)
            row.update({f"cer_{c}": st["cer_gain"], f"sharpe_{c}": st["sharpe"], f"turnover_{c}": st["turnover"],
                        f"sharpe_bench_{c}": st["sharpe_bench"]})
        oos.append(row)
    # update-note window, h = 1, 3, 6, 12
    for k in main:
        for h in (1, 3, 6, 12):
            fc = pr.oos_forecasts(r, preds[k], h, ua, rc["update_note_oos_start"], ub)
            recm = rec.reindex(fc.index + 1).values == 1
            cw, p = pr.clark_west(fc, 0 if h == 1 else h)
            oos.append({"pred": k, "window": "update", "h": h, "n": len(fc), "r2os": pr.r2_os(fc), "cw": cw,
                        "cw_p": p, "r2os_rec": pr.r2_os(fc, recm), "r2os_exp": pr.r2_os(fc, ~recm)})
    oos = pd.DataFrame(oos)
    rx = r.loc[rc["oos_start"]:rc["oos_end"]] / 100
    market_sharpe = float(rx.mean() / rx.std())

    # ------------------------------------------------ correlations (Table 1 analogues)
    cd = {"ms": jlmz, "fs": I["fs"], "fs_noSB": I["fs_noSB"], "bw": bw["bw"], "hjtz": pls}
    if fs_sel is not None:
        cd["fs_sel"] = I["fs_sel"]
    cdf = pd.concat(cd, axis=1)
    corr = {"paper": cdf.loc[a:b].corr(), "update": cdf.loc[ua:ub].corr()}

    # ------------------------------------------------ pre-registered fidelity criterion (c)
    f = oos[(oos.pred == "fs") & (oos.window == "paper")].iloc[0]
    alpha_c = cfg["success_criteria"]["alpha_fidelity"]
    crit_c = {"criterion": "fidelity", "r2os": float(f["r2os"]), "cw": float(f["cw"]), "cw_p": float(f["cw_p"]),
              "threshold_p": alpha_c, "met": bool(f["r2os"] > 0 and f["cw_p"] < alpha_c),
              "window": f"{rc['oos_start']} to {rc['oos_end']}", "n": int(f["n"]), "index": "fs (pre-registered)"}
    crit_rerun = None
    if fs_sel is not None:
        g = oos[(oos.pred == "fs_sel") & (oos.window == "paper")].iloc[0]
        crit_rerun = {"criterion": "fidelity rerun with the variant chosen by correlation with the authors' index "
                      "(post hoc, run once)", "r2os": float(g["r2os"]), "cw": float(g["cw"]), "cw_p": float(g["cw_p"]),
                      "threshold_p": alpha_c, "met": bool(g["r2os"] > 0 and g["cw_p"] < alpha_c),
                      "window": crit_c["window"], "n": int(g["n"])}
    # ------------------------------------------------ sample counts (deviations table)
    win = filings[(filings["ym"] >= pd.Period(a, "M")) & (filings["ym"] <= pd.Period(b, "M"))]
    mk = win[~win["ffind"].isin(cfg["data"]["exclude_ffind_market"])]
    sb = mk["form"].isin(["10KSB", "10KSB40", "10QSB"])
    counts = {"n_filings": len(mk), "n_ciks": mk["cik"].nunique(), "n_filings_noSB": int((~sb).sum()),
              "n_ciks_noSB": mk.loc[~sb, "cik"].nunique(), "words_10k": float(mk.loc[mk["is_10k"], "n_words"].mean()),
              "words_10q": float(mk.loc[~mk["is_10k"], "n_words"].mean()),
              "min_4m": int(I["n_filings_4m"].loc[a:b].min())}
    return {"indices": I, "insample": ins, "regimes": reg, "oos": oos, "forecasts": fcs, "corr": corr,
            "market_sharpe": market_sharpe, "criterion_c": crit_c, "criterion_c_rerun": crit_rerun, "counts": counts}
