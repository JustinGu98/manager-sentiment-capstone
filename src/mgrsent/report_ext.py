"""Phases 2 and 3: LaTeX tables, figures and number macros for the manuscript, built only from the result files
that extension.run writes (results/phase2_*, results/phase3_*, results/criteria.json)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import ml
from .report import BLUE, GREY, LIGHT, MID, NAVY, RED, Macros, _shade, num

FILES = ["phase2_market", "phase2_panel", "phase2_rotation", "phase2_ml", "phase2_ml_level_robustness",
         "phase2_ml_tuning", "phase2_ml_shap_mean_abs", "phase2_lm", "phase3_timing", "phase3_subperiods",
         "phase3_regimes", "phase3_robustness", "phase3_posthoc_constant_weight", "phase2_rotation_returns",
         "phase2_market_index", "phase2_market_forecasts", "phase2_panel_forecasts", "phase2_lm_forecasts",
         "phase2_lm_index", "phase2_lm_documents", "phase2_ml_forecasts"]
MODELS = {"ols": "OLS (kitchen sink)", "ridge": "Ridge", "enet": "Elastic net", "rf": "Random forest",
          "gbr": "Gradient boosting", "combination": "Equal-weight combination"}
LM = {"finbert_tone": "FinBERT tone of MD\\&A", "lm_tone": "Dictionary tone of the same MD\\&A",
      "main_tone": "Main-document dictionary tone, same filings"}
FC = {"sentiment (detrended)": "Sentiment, detrended (main)", "sentiment (level)": "Sentiment, level (paper)",
      **{f"ML {k}": f"ML: {v}" for k, v in MODELS.items()},
      "LM finbert_tone": "MD\\&A: FinBERT", "LM lm_tone": "MD\\&A: dictionary", "LM main_tone": "MD\\&A sample: main document"}


def available(out: Path) -> bool:
    return all((out / f"{f}.csv").exists() for f in FILES) and "economic" in json.loads(
        (out / "criteria.json").read_text())


def load(out: Path) -> dict:
    R = {f: pd.read_csv(out / f"{f}.csv") for f in FILES}
    R["criteria"] = json.loads((out / "criteria.json").read_text())
    R["lm_validation"] = json.loads((out / "phase2_lm_validation.json").read_text())
    f = out / "phase1_posthoc_post_publication.csv"
    R["phase1_posthoc_post_publication"] = pd.read_csv(f) if f.exists() else None
    return R


def _row(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).values
    if m.sum() != 1:
        raise KeyError(kw)
    return df[m].iloc[0]


def ci(lo, hi, d=2, pct=False):
    return f"[{num(lo, d, pct)}, {num(hi, d, pct)}]"


def win(s: str) -> str:
    return s.replace("-", ":")


def p3(x):
    return num(x, 3)


# ---------------------------------------------------------------- tables
def table_criteria(R: dict, cfg: dict, path: Path):
    """Main text: every pre-registered criterion, its threshold and the result."""
    c = R["criteria"]
    a, b, f, g = c["primary_statistical"], c["economic"], c["fidelity"], c["fidelity_rerun_post_hoc"]
    yn = lambda ok: "Yes" if ok else "No"
    L = [r"\begin{tabular}{p{0.37\linewidth}lll}", r"\toprule", r"Test & Threshold & Result & Passed \\", r"\midrule",
         r"\multicolumn{4}{l}{\textit{(a) Primary, statistical: industry panel, " + win(a["window"]) +
         f", {a['n_industries']} industries, {a['n']:,} industry-months}}}} \\\\",
         f"Pooled $R^2_{{OS}}$ (\\%) & $>0$ & {num(a['r2os'], 2, True)} & {yn(a['r2os'] > 0)} \\\\",
         f"Panel Clark-West, one-sided $p$ & $<{num(a['threshold_p'])}$ & {num(a['cw'])} ($p={p3(a['cw_p'])}$) & "
         f"{yn(a['cw_p'] < a['threshold_p'])} \\\\",
         f"Pooled slope, month-clustered $t$ & $<0$ & {num(a['slope_full'])} ($t={num(a['slope_t_cluster'])}$) & "
         f"{yn(a['slope_full'] < 0)} \\\\",
         r"\textbf{Criterion (a)} & & & \textbf{" + ("Met" if a["met"] else "Not met") + r"} \\", r"\midrule",
         r"\multicolumn{4}{l}{\textit{(b) Economic: long-short industry rotation, " + str(b["cost_bp"]) +
         r" bp per unit of turnover, " + win(b["window"]) + r"}} \\",
         f"Net Sharpe ratio (monthly) & $>0$ & {num(b['sharpe_net'], 3)} & {yn(b['sharpe_net'] > 0)} \\\\",
         f"Net FF5 + momentum $\\alpha$ (\\% per month), NW $t$ & $>0$ & {num(b['alpha_net'])} ($t={num(b['alpha_t_nw'])}$) "
         f"& {yn(b['alpha_net'] > 0)} \\\\",
         f"Stationary-bootstrap one-sided $p$ of $\\alpha$ & $\\le{num(b['threshold_p'])}$ & {p3(b['alpha_p_boot'])} & "
         f"{yn(b['alpha_p_boot'] <= b['threshold_p'])} \\\\",
         r"\textbf{Criterion (b)} & & & \textbf{" + ("Met" if b["met"] else "Not met") + r"} \\", r"\midrule",
         r"\multicolumn{4}{l}{\textit{(c) Secondary, fidelity: market-level filings index, " + win(f["window"]) + r"}} \\",
         f"$R^2_{{OS}}$ (\\%), pre-registered index & $>0$ & {num(f['r2os'], 2, True)} & {yn(f['r2os'] > 0)} \\\\",
         f"Clark-West one-sided $p$, pre-registered index & $<{num(f['threshold_p'])}$ & {num(f['cw'])} ($p={p3(f['cw_p'])}$) "
         f"& {yn(f['cw_p'] < f['threshold_p'])} \\\\",
         r"\textbf{Criterion (c)} & & & \textbf{" + ("Met" if f["met"] else "Not met") + r"} \\",
         f"\\textit{{Post hoc rerun, chosen variant:}} $R^2_{{OS}}$, $p$ & & {num(g['r2os'], 2, True)}, $p={p3(g['cw_p'])}$ & "
         + ("Met" if g["met"] else "Not met") + r" \\",
         r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


def table_rotation(R: dict, cfg: dict, path: Path):
    """Main text: the rotation strategy (detrended predictor) at every cost level."""
    rot = R["phase2_rotation"]
    L = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
         r"Cost (bp) & Mean (\% p.m.) & Sharpe (monthly) & 90\% interval & FF5+UMD $\alpha$ (NW $t$) & Bootstrap $p$ & Max.\ drawdown (\%) \\",
         r"\midrule"]
    for c in sorted(rot["cost_bp"].unique()):
        r = _row(rot, pred="detrended", cost_bp=c)
        L.append(f"{int(c)} & {num(r['mean'])} & {num(r['sharpe'], 3)} & {ci(r['sharpe_lo'], r['sharpe_hi'], 3)} & "
                 f"{num(r['alpha_ff5m'])} ({num(r['alpha_ff5m_t'])}) & {p3(r['alpha_ff5m_p'])} & "
                 f"{num(r['maxdd'], 1, True)} \\\\")
    r = _row(rot, pred="detrended", cost_bp=cfg["costs"]["main_bp"])
    L += [r"\midrule", r"\multicolumn{7}{p{0.95\linewidth}}{\footnotesize Mean turnover " + num(r["turnover"]) +
          r" per month (sum of absolute weight changes of both legs after drift; the first month counts 2). "
          r"Factor loadings at " + str(cfg["costs"]["main_bp"]) + r" bp: SMB " + num(r["beta_SMB"]) + ", HML " +
          num(r["beta_HML"]) + ", RMW " + num(r["beta_RMW"]) + ", CMA " + num(r["beta_CMA"]) + ", UMD " +
          num(r["beta_Mom"]) + r".} \\", r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


def table_forecasts(R: dict, cfg: dict, path: Path):
    """Annex: market-level forecasts, 2005:01 to 2026:01."""
    mk, mlr, mll, lm = R["phase2_market"], R["phase2_ml"], R["phase2_ml_level_robustness"], R["phase2_lm"]
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Forecast & $R^2_{OS}$ (\%) & MSFE-adj & One-sided $p$ & Bonferroni $p$ & Edge share (\%) \\", r"\midrule",
         r"\multicolumn{6}{l}{\textit{A. Single-index forecasts, filings index of all operating filers}} \\"]
    for k, lab in (("detrended", "Sentiment, detrended (main)"), ("level", "Sentiment, level (paper's form)")):
        r = _row(mk, pred=k)
        L.append(f"{lab} & {num(r['r2os'], 2, True)} & {num(r['cw'])} & {p3(r['cw_p'])} & & \\\\")
    L.append(r"\multicolumn{6}{l}{\textit{B. ML with the 14 Goyal-Welch predictors and detrended sentiment}} \\")
    for k, lab in MODELS.items():
        r = _row(mlr, model=k)
        bp = p3(r["bonferroni_p"]) if pd.notna(r["bonferroni_p"]) else ""
        es = num(r["edge_share"], 0, True) if k not in ("ols", "combination") else ""
        L.append(f"{lab} & {num(r['r2os'], 2, True)} & {num(r['cw'])} & {p3(r['cw_p'])} & {bp} & {es} \\\\")
    L.append(r"\multicolumn{6}{l}{\textit{C. Robustness: ML with the sentiment level instead of the detrended index}} \\")
    for k, lab in MODELS.items():
        r = _row(mll, model=k)
        bp = p3(r["bonferroni_p"]) if pd.notna(r["bonferroni_p"]) else ""
        es = num(r["edge_share"], 0, True) if k not in ("ols", "combination") else ""
        L.append(f"{lab} & {num(r['r2os'], 2, True)} & {num(r['cw'])} & {p3(r['cw_p'])} & {bp} & {es} \\\\")
    L.append(r"\multicolumn{6}{l}{\textit{D. Indices from the MD\&A sample (" + f"{cfg['lm']['per_month']}" +
             r" filings per month), detrended}} \\")
    for k, lab in LM.items():
        r = _row(lm, index=k)
        L.append(f"{lab} & {num(r['r2os'], 2, True)} & {num(r['cw'])} & {p3(r['cw_p'])} & & \\\\")
    dm = R["lm_validation"]["dm_finbert_vs_lm"]
    e = _row(mlr, model="enet")
    L += [r"\bottomrule",
          r"\multicolumn{6}{p{0.95\linewidth}}{\footnotesize Benchmark: the historical mean. Bonferroni: one-sided "
          r"$p$ times five models. Edge share: share of the annual retunes in which some hyperparameter was chosen "
          r"at the edge of its grid. Diebold-Mariano test of FinBERT against dictionary tone of the same MD\&A: "
          + f"{num(dm['dm'])} (two-sided $p={p3(dm['p_two_sided'])}$). Elastic net: {int(e['fits_not_converged']):,} "
          f"of {int(e['fits']):,} fits stopped before the solver's convergence tolerance." + r"} \\",
          r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


def table_timing(R: dict, cfg: dict, path: Path):
    """Annex: market timing with each market-level forecast (gamma = 5, weight in [0, 1.5])."""
    tt, c = R["phase3_timing"], cfg["costs"]["main_bp"]
    L = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{CER gain (\% p.a.)} & \multicolumn{2}{c}{Sharpe (monthly)} & & \\"
         r" \cmidrule(lr){2-4}\cmidrule(lr){5-6}",
         f"Forecast & {c} bp & 90\\% interval & 50 bp & {c} bp & 90\\% interval & Max.\\ DD (\\%) & Mean weight \\\\",
         r"\midrule"]
    for k, lab in FC.items():
        r, r50 = _row(tt, forecast=k, cost_bp=c), _row(tt, forecast=k, cost_bp=50)
        L.append(f"{lab} & {num(r['cer_gain'])} & {ci(r['cer_lo'], r['cer_hi'])} & {num(r50['cer_gain'])} & "
                 f"{num(r['sharpe'], 3)} & {ci(r['sharpe_lo'], r['sharpe_hi'], 3)} & {num(r['maxdd'], 1, True)} & "
                 f"{num(r['w_mean'])} \\\\")
    b = _row(tt, forecast="sentiment (detrended)", cost_bp=c)
    L += [r"\bottomrule",
          r"\multicolumn{8}{p{0.97\linewidth}}{\footnotesize CER gain: certainty-equivalent return of the "
          r"forecast's strategy minus that of the historical-mean strategy, annualised. Historical-mean strategy at "
          + f"{c} bp: Sharpe {num(b['sharpe_bench'], 3)}, maximum drawdown {num(b['maxdd_bench'], 1, True)}\\%. "
          r"No multiple-testing adjustment across the " + str(len(FC)) + r" forecasts.} \\",
          r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


def table_posthoc(R: dict, cfg: dict, path: Path):
    """Annex, post hoc: the OLS timing strategy against a constant weight equal to its average weight."""
    d = R["phase3_posthoc_constant_weight"]
    L = [r"\begin{tabular}{rrrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{OLS minus constant weight} & \multicolumn{2}{c}{Constant minus historical mean} & "
         r"\multicolumn{3}{c}{OLS / constant weight} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
         r"Cost (bp) & CER (\% p.a.) & 90\% interval & CER (\% p.a.) & 90\% interval & Sharpe & Max.\ DD (\%) & Turnover \\",
         r"\midrule"]
    for _, r in d.iterrows():
        L.append(f"{int(r['cost_bp'])} & {num(r['cer_forecast_minus_const'])} & {ci(r['cer_fc_lo'], r['cer_fc_hi'])} & "
                 f"{num(r['cer_const_minus_hist_mean'])} & {ci(r['cer_const_lo'], r['cer_const_hi'])} & "
                 f"{num(r['sharpe_forecast'], 3)} / {num(r['sharpe_const'], 3)} & "
                 f"{num(r['maxdd_forecast'], 1, True)} / {num(r['maxdd_const'], 1, True)} & "
                 f"{num(r['turnover_forecast'], 3)} / {num(r['turnover_const'], 3)} \\\\")
    r = d.iloc[0]
    L += [r"\bottomrule",
          r"\multicolumn{8}{p{0.97\linewidth}}{\footnotesize Constant weight " + num(r["w_const"]) +
          r" in equities every month, the OLS strategy's average weight over the whole window (an ex post choice, so "
          r"not an implementable strategy); the historical-mean strategy's average weight is " + num(r["w_hist_mean"]) +
          r". Same window (" + str(int(r["n"])) + r" months), costs and cost rule as the OLS strategy. Paired "
          r"stationary-bootstrap intervals.} \\", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


def table_subperiods(R: dict, cfg: dict, path: Path):
    s, g = R["phase3_subperiods"], R["phase3_regimes"]
    L = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Market} & \multicolumn{2}{c}{Industry panel} & \multicolumn{2}{c}{Rotation, "
         + str(cfg["costs"]["main_bp"]) + r" bp} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Period & Months & $R^2_{OS}$ (\%) & CW $p$ & CER (\% p.a.) & $R^2_{OS}$ (\%) & CW $p$ & Sharpe & $\alpha$ (NW $t$) \\",
         r"\midrule", r"\multicolumn{9}{l}{\textit{A. Subperiods (by return month)}} \\"]
    lab = {"full": "Full, 2005:01 to 2026:01", "before 2008": "2005:01 to 2007:12", "2008 to 2014": "2008:01 to 2014:12",
           "2015 onward": "2015:01 to 2026:01", "2020 onward": "2020:01 to 2026:01"}
    for _, r in s.iterrows():
        L.append(f"{lab[r['period']]} & {int(r['n_months'])} & {num(r['market_r2os'], 2, True)} & {p3(r['market_cw_p'])} & "
                 f"{num(r['market_cer_gain'])} & {num(r['panel_r2os'], 2, True)} & {p3(r['panel_cw_p'])} & "
                 f"{num(r['rot_sharpe'], 3)} & {num(r['rot_alpha'])} ({num(r['rot_alpha_t'])}) \\\\")
    L += [r"\midrule", r"\multicolumn{9}{l}{\textit{B. NBER recessions and expansions (last column: rotation mean net return, \% per month)}} \\"]
    for _, r in g.iterrows():
        L.append(f"{r['regime'].capitalize()} & {int(r['n_months'])} & {num(r['market_r2os'], 2, True)} & & & "
                 f"{num(r['panel_r2os'], 2, True)} & & {num(r['rot_sharpe'], 3)} & {num(r['rot_mean'])} \\\\")
    pp = R.get("phase1_posthoc_post_publication")
    if pp is not None:
        r = pp.iloc[0]
        L += [r"\midrule", r"\multicolumn{9}{l}{\textit{C. Post hoc, not pre-registered: the authors' published "
              r"index after the paper's sample}} \\",
              f"{r['first_target'].replace('-', ':')} to {r['last_target'].replace('-', ':')} & {int(r['n'])} & "
              f"{num(r['r2os'], 2, True)} & {p3(r['cw_p'])} & & & & & \\\\"]
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


ROB = {"main: main document, form-adjusted, detrended, equal weights": "Main specification",
       "level predictor (paper), recursively standardised": "Level predictor (paper's form)",
       "text base: SRAF summary counts": "Text base: SRAF summary counts",
       "firm tone weighted by dictionary words": "Firm tone weighted by dictionary words",
       "10-K forms only (no form adjustment needed)": "10-K forms only",
       "10-K and 10-Q, no form-type adjustment": "10-K and 10-Q, no form-type adjustment"}


def table_robustness(R: dict, cfg: dict, path: Path):
    d = R["phase3_robustness"]
    L = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Market} & \multicolumn{4}{c}{Industry panel} & \multicolumn{2}{c}{Rotation, "
         + str(cfg["costs"]["main_bp"]) + r" bp} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(lr){8-9}",
         r"Variant & $R^2_{OS}$ (\%) & CW $p$ & $R^2_{OS}$ (\%) & CW $p$ & Slope & Industries & Sharpe & $\alpha$ ($p$) \\",
         r"\midrule"]
    for _, r in d.iterrows():
        L.append(f"{ROB[r['variant']]} & {num(r['market_r2os'], 2, True)} & {p3(r['market_cw_p'])} & "
                 f"{num(r['panel_r2os'], 2, True)} & {p3(r['panel_cw_p'])} & {num(r['panel_slope'])} & "
                 f"{int(r['n_industries'])} & {num(r['rot_sharpe'], 3)} & {num(r['rot_alpha'])} ({p3(r['rot_alpha_p'])}) \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- figures
def _per(s: pd.Series) -> pd.PeriodIndex:
    return pd.PeriodIndex(s, freq="M")


def _csse(df: pd.DataFrame) -> pd.Series:
    """Cumulative (historical-mean SSE minus model SSE), by return month t+1."""
    d = (df["y"] - df["f_bench"]) ** 2 - (df["y"] - df["f_model"]) ** 2
    s = pd.Series(d.values, index=_per(df["t"]) + 1)
    return s.groupby(level=0).sum().cumsum()


def fig_oos(R: dict, out: Path, path: Path, bw: pd.DataFrame):
    p1 = pd.read_csv(out / "phase1_forecasts.csv")
    fig, ax = plt.subplots(2, 1, figsize=(7, 6.6))
    _shade(ax[0], bw["recess"].loc["2007-01":"2014-12"])
    for k, lab, col, ls in (("ms", "Authors' published index", NAVY, "-"), ("fs", "Our filings index, pre-registered", GREY, "--"),
                            ("fs_sel", "Our filings index, chosen variant (post hoc)", MID, "-")):
        s = _csse(p1[p1["pred"] == k])
        ax[0].plot(s.index.to_timestamp(), s.values, color=col, ls=ls, lw=1.2, label=lab)
    ax[0].axhline(0, color=GREY, lw=0.4)
    ax[0].set_title("A. Paper window, 2007 to 2014 (market excess return)", loc="left", color=NAVY, fontsize=9)
    ax[0].set_ylabel("Cumulative SSE difference")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=7, frameon=False)
    _shade(ax[1], bw["recess"].loc["2005-01":])
    mf = R["phase2_market_forecasts"]
    s = _csse(mf[mf["pred"] == "detrended"])
    ax[1].plot(s.index.to_timestamp(), s.values, color=NAVY, lw=1.2, label="Market: filings index, detrended")
    pf = R["phase2_panel_forecasts"]
    d = ((pf["y"] - pf["f_bench"]) ** 2 - (pf["y"] - pf["f_model"]) ** 2).groupby(_per(pf["t"]) + 1).mean().cumsum()
    ax[1].plot(d.index.to_timestamp(), d.values, color=RED, lw=1.2, label="Industry panel: mean across industries")
    lf = R["phase2_lm_forecasts"]
    s = _csse(lf[lf["index"] == "finbert_tone"])
    ax[1].plot(s.index.to_timestamp(), s.values, color=MID, lw=1.0, ls="--", label="Market: FinBERT MD\\&A index".replace("\\&", "&"))
    mlf = R["phase2_ml_forecasts"]
    s = _csse(mlf[mlf["model"] == "combination"])
    ax[1].plot(s.index.to_timestamp(), s.values, color=GREY, lw=1.0, label="Market: ML equal-weight combination")
    ax[1].axhline(0, color=GREY, lw=0.4)
    ax[1].set_title("B. Long sample, 2005 to 2026", loc="left", color=NAVY, fontsize=9)
    ax[1].set_ylabel("Cumulative SSE difference")
    ax[1].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})  # byte-reproducible
    plt.close(fig)


def fig_rotation(R: dict, cfg: dict, path: Path, bw: pd.DataFrame):
    rr = R["phase2_rotation_returns"]
    idx = _per(rr["month"])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    _shade(ax, bw["recess"].loc[str(idx[0]):])
    cols = {0: NAVY, 10: MID, 25: GREY, 50: RED}
    for c in sorted({0, cfg["costs"]["main_bp"], *cfg["costs"]["robustness_bp"]}):
        net = rr["gross"] - c / 100.0 * rr["turnover"]
        assert c != cfg["costs"]["main_bp"] or np.allclose(net, rr["net"])
        ax.plot(idx.to_timestamp(), net.cumsum().values, color=cols.get(c, BLUE), lw=1.2 if c == 10 else 0.9,
                label=f"{c} bp" + (" (pre-registered)" if c == cfg["costs"]["main_bp"] else ""))
    ax.axhline(0, color=GREY, lw=0.4)
    ax.set_ylabel("Cumulative net return (%)")
    ax.legend(loc="lower left", fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})  # byte-reproducible
    plt.close(fig)


def fig_ml(R: dict, path: Path):
    mlr, mll, sh = R["phase2_ml"], R["phase2_ml_level_robustness"], R["phase2_ml_shap_mean_abs"]
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ks = list(MODELS)
    x = np.arange(len(ks))
    a = [100 * _row(mlr, model=k)["r2os"] for k in ks]
    b = [100 * _row(mll, model=k)["r2os"] for k in ks]
    ax[0].bar(x - 0.2, a, 0.4, color=NAVY, label="Detrended sentiment (main)")
    ax[0].bar(x + 0.2, b, 0.4, color=LIGHT, label="Sentiment level")
    ax[0].axhline(0, color=GREY, lw=0.5)
    ax[0].set_xticks(x, ["OLS", "Ridge", "E-net", "RF", "GBR", "Comb."], fontsize=8)
    ax[0].set_ylabel("$R^2_{OS}$ (%)")
    ax[0].set_title("A. Out-of-sample $R^2$ by model", loc="left", color=NAVY, fontsize=9)
    ax[0].legend(loc="lower right", fontsize=7)
    s = sh.set_index("feature")
    s = s.loc[s.mean(axis=1).sort_values().index]
    y = np.arange(len(s))
    ax[1].barh(y - 0.2, s["rf"], 0.4, color=MID, label="Random forest")
    ax[1].barh(y + 0.2, s["gbr"], 0.4, color=NAVY, label="Gradient boosting")
    ax[1].set_yticks(y, s.index, fontsize=7)
    for t in ax[1].get_yticklabels():
        if t.get_text() == "sentiment":
            t.set_color(RED)
            t.set_fontweight("bold")
    ax[1].set_xlabel("Mean |SHAP| (percentage points)")
    ax[1].set_title("B. Feature attributions", loc="left", color=NAVY, fontsize=9)
    ax[1].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})  # byte-reproducible
    plt.close(fig)


def fig_lm(R: dict, path: Path, bw: pd.DataFrame):
    L = R["phase2_lm_index"].set_index("month")
    L.index = _per(L.index)
    M = R["phase2_market_index"].set_index("month")
    M.index = _per(M.index)
    docs = R["phase2_lm_documents"]
    z = lambda s: (s - s.mean()) / s.std()
    fig, ax = plt.subplots(2, 1, figsize=(7, 6.4), gridspec_kw={"height_ratios": [1, 1]})
    _shade(ax[0], bw["recess"].loc[str(L.index[0]):])
    for s, lab, col, lw in ((L["finbert_tone"], "FinBERT tone, MD&A sample", MID, 1.0),
                            (L["lm_tone"], "Dictionary tone, same MD&A", NAVY, 1.0),
                            (M["level"], "Main filings index (all operating filers)", GREY, 0.9)):
        s = s.dropna()
        ax[0].plot(s.index.to_timestamp(), z(s).values, color=col, lw=lw, label=lab)
    ax[0].axhline(0, color=GREY, lw=0.4)
    ax[0].set_ylabel("Standardised level")
    ax[0].set_title("A. Monthly indices (4-month pooled mean, form-type adjusted)", loc="left", color=NAVY, fontsize=9)
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7)
    d = docs.dropna(subset=["finbert_tone", "lm_tone"])
    ax[1].scatter(100 * d["lm_tone"], d["finbert_tone"], s=2, color=NAVY, alpha=0.15, lw=0)
    ax[1].set_xlabel("Dictionary tone of the MD&A (% of dictionary words)")
    ax[1].set_ylabel("FinBERT tone\n(positive minus negative sentences, share)")
    ax[1].set_title(f"B. {len(d):,} MD&A sections, correlation {d['finbert_tone'].corr(d['lm_tone']):.2f}",
                    loc="left", color=NAVY, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})  # byte-reproducible
    plt.close(fig)


# ---------------------------------------------------------------- macros
def _int(x) -> str:
    return f"{int(x):,}".replace(",", "{,}")


def macros(M: Macros, R: dict, cfg: dict):
    c = R["criteria"]
    a, b = c["primary_statistical"], c["economic"]
    ind = c["industries"]
    ex = cfg["extension"]
    per = lambda s: s.replace("-", ":")
    M.add("ExtOosStart", per(ex["oos_start"]))
    M.add("ExtOosEnd", per(ex["oos_end"]))
    M.add("ExtIndexStart", per(ex["index_start"]))
    M.add("ExtNMonths", str(a["n_months"]))
    # design parameters quoted in the text (config.yaml)
    ic, tc = cfg["index"], cfg["timing"]
    M.add("CostMain", str(cfg["costs"]["main_bp"]))
    M.add("CostPaper", str(max(cfg["costs"]["robustness_bp"])))
    M.add("RiskAversion", str(tc["gamma"]))
    M.add("WMin", str(tc["w_min"]).rstrip("0").rstrip("."))
    M.add("WMax", str(tc["w_max"]))
    M.add("MaMonths", str(ic["ma_months"]))
    M.add("MaLag", str(ic["ma_months"] - 1))
    M.add("DetrendMonths", str(ic["detrend_months"]))
    M.add("DetrendMinObs", str(ic["detrend_min_obs"]))
    M.add("SeasonalMonths", str(ic["seasonal_window"]))
    M.add("IndMinFilings", str(ic["industry_min_filings"]))
    M.add("NGwPredictors", str(len(cfg["ml"]["features"]) - 1))
    M.add("NMlModels", str(len(cfg["ml"]["models"])))
    M.add("CiLevelPct", str(int(round(100 * cfg["success_criteria"]["bootstrap_ci_level"]))))
    M.add("AlphaPrimaryPct", str(int(round(100 * cfg["success_criteria"]["alpha_primary"]))))
    M.add("AlphaEconomic", num(cfg["success_criteria"]["alpha_economic"]))
    M.add("CritA", "met" if a["met"] else "not met")
    M.add("CritB", "met" if b["met"] else "not met")
    M.add("PanelRsq", num(a["r2os"], 2, True))
    M.add("PanelCw", num(a["cw"]))
    M.add("PanelCwP", num(a["cw_p"], 3))
    M.add("PanelSlope", num(a["slope_full"]))
    M.add("PanelSlopeT", num(a["slope_t_cluster"]))
    M.add("PanelN", _int(a["n"]))
    M.add("NIndustries", str(ind["with_index"]))
    M.add("NIndDropped", str(len(ind["dropped"])))
    M.add("NIndMedian", str(int(ind["median_per_month"])))
    pl = _row(R["phase2_panel"], pred="level")
    M.add("PanelLevelRsq", num(pl["r2os"], 2, True))
    M.add("PanelLevelCwP", num(pl["cw_p"], 3))
    pd_ = _row(R["phase2_panel"], pred="detrended")
    M.add("PanelSlopeNegShare", num(pd_["slope_oos_neg_share"], 0, True))
    M.add("RotSharpe", num(b["sharpe_net"], 3))
    M.add("RotAlpha", num(b["alpha_net"]))
    M.add("RotAlphaT", num(b["alpha_t_nw"]))
    M.add("RotAlphaP", num(b["alpha_p_boot"], 3))
    rot = R["phase2_rotation"]
    for cb, w in ((0, "Gross"), (10, "Ten"), (25, "TwentyFive"), (50, "Fifty")):
        r = _row(rot, pred="detrended", cost_bp=cb)
        M.add(f"Rot{w}Mean", num(r["mean"]))
        M.add(f"Rot{w}Sharpe", num(r["sharpe"], 3))
        M.add(f"Rot{w}SharpeAnn", num(r["sharpe_ann"]))
        M.add(f"Rot{w}Alpha", num(r["alpha_ff5m"]))
        M.add(f"Rot{w}AlphaT", num(r["alpha_ff5m_t"]))
        M.add(f"Rot{w}AlphaP", num(r["alpha_ff5m_p"], 3))
        M.add(f"Rot{w}Maxdd", num(-r["maxdd"], 0, True))
    r = _row(rot, pred="detrended", cost_bp=cfg["costs"]["main_bp"])
    M.add("RotTurnover", num(r["turnover"]))
    M.add("RotMom", num(r["beta_Mom"]))
    M.add("RotSharpeLo", num(r["sharpe_lo"], 3))
    M.add("RotSharpeHi", num(r["sharpe_hi"], 3))
    M.add("RotQuintile", str(int(round(100 * ex["rotation_quantile"]))))
    rl = _row(rot, pred="level", cost_bp=cfg["costs"]["main_bp"])
    M.add("RotLevelAlpha", num(rl["alpha_ff5m"]))
    M.add("RotLevelAlphaP", num(rl["alpha_ff5m_p"], 3))
    mk = R["phase2_market"]
    for k, n in (("detrended", "Det"), ("level", "Lev")):
        r = _row(mk, pred=k)
        M.add(f"Mkt{n}Rsq", num(r["r2os"], 2, True))
        M.add(f"Mkt{n}CwP", num(r["cw_p"], 3))
    # ML
    mlr, mll, tun = R["phase2_ml"], R["phase2_ml_level_robustness"], R["phase2_ml_tuning"]
    nm = {"ols": "Ols", "ridge": "Ridge", "enet": "Enet", "rf": "Rf", "gbr": "Gbr", "combination": "Comb"}
    for k, n in nm.items():
        r, rl = _row(mlr, model=k), _row(mll, model=k)
        M.add(f"Ml{n}Rsq", num(r["r2os"], 1, True))
        M.add(f"Ml{n}CwP", num(r["cw_p"], 3))
        M.add(f"MlLev{n}Rsq", num(rl["r2os"], 2, True))
        if k not in ("ols", "combination"):
            M.add(f"Ml{n}Edge", num(r["edge_share"], 0, True))
    M.add("MlBestRsq", num(mlr["r2os"].max(), 1, True))
    M.add("MlLevBestRsq", num(mll["r2os"].max(), 2, True))
    M.add("MlMinBonf", num(mlr["bonferroni_p"].min(), 2))
    M.add("NRetunes", str(int(_row(mlr, model="ridge")["n_retunes"])))
    M.add("NFeatures", str(len(cfg["ml"]["features"])))
    M.add("RfDepthOne", str(int(((tun["model"] == "rf") & (tun["max_depth"] == 1)).sum())))
    M.add("GbrDepthOne", str(int(((tun["model"] == "gbr") & (tun["max_depth"] == 1)).sum())))
    amax = ml.expand_grid(cfg["ml"]["grids"]["ridge"])["alpha"][-1]
    M.add("RidgeMaxAlpha", str(int((np.isclose(tun.loc[tun["model"] == "ridge", "alpha"], amax)).sum())))
    e = _row(mlr, model="enet")
    M.add("EnetFits", _int(e["fits"]))
    M.add("EnetNotConv", _int(e["fits_not_converged"]))
    M.add("EnetNotConvPct", num(e["fits_not_converged"] / e["fits"], 0, True))
    f = R["phase2_ml_forecasts"]
    f = f[f["model"] == "combination"]
    d = (f["y"] - f["f_bench"]) ** 2 - (f["y"] - f["f_model"]) ** 2      # > 0: the forecast beats the mean
    M.add("MlCombWorstThreeShare", num(d.nsmallest(3).sum() / d.sum(), 0, True))
    sh = R["phase2_ml_shap_mean_abs"].set_index("feature")
    rk = sh.rank(ascending=False)
    M.add("ShapRankRf", str(int(rk.loc["sentiment", "rf"])))
    M.add("ShapRankGbr", str(int(rk.loc["sentiment", "gbr"])))
    # language model
    lm, v = R["phase2_lm"], R["lm_validation"]
    for k, n in (("finbert_tone", "Fin"), ("lm_tone", "Dict"), ("main_tone", "Main")):
        r = _row(lm, index=k)
        M.add(f"Lm{n}Rsq", num(r["r2os"], 2, True))
        M.add(f"Lm{n}Cw", num(r["cw"]))
        M.add(f"Lm{n}CwP", num(r["cw_p"], 3))
    M.add("NDocs", _int(v["n_docs"]))
    M.add("LmPerMonth", str(cfg["lm"]["per_month"]))
    M.add("CorrDocFinDict", num(v["corr_doc_finbert_lm_same_mdna"]))
    M.add("CorrDocDictMain", num(v["corr_doc_lm_mdna_main"]))
    M.add("CorrIdxFinDict", num(v["corr_index_finbert_lm"]))
    M.add("CorrIdxFinMkt", num(v["corr_index_finbert_full_market"]))
    M.add("DmStat", num(v["dm_finbert_vs_lm"]["dm"]))
    M.add("DmP", num(v["dm_finbert_vs_lm"]["p_two_sided"], 3))
    # timing
    tt, cm = R["phase3_timing"], cfg["costs"]["main_bp"]
    for k, n in (("sentiment (detrended)", "Det"), ("sentiment (level)", "Lev"), ("ML ols", "Ols"),
                 ("ML combination", "Comb"), ("LM finbert_tone", "Fin"), ("LM lm_tone", "Dict")):
        r, r50 = _row(tt, forecast=k, cost_bp=cm), _row(tt, forecast=k, cost_bp=50)
        M.add(f"Tim{n}Cer", num(r["cer_gain"]))
        M.add(f"Tim{n}CerLo", num(r["cer_lo"]))
        M.add(f"Tim{n}CerHi", num(r["cer_hi"]))
        M.add(f"Tim{n}CerFifty", num(r50["cer_gain"]))
        M.add(f"Tim{n}Sharpe", num(r["sharpe"], 3))
        M.add(f"Tim{n}W", num(r["w_mean"]))
        M.add(f"Tim{n}Turn", num(r["turnover"], 3))
    M.add("TimBenchSharpe", num(_row(tt, forecast="ML ols", cost_bp=cm)["sharpe_bench"], 3))
    M.add("NTimingForecasts", str(tt["forecast"].nunique()))
    # post hoc constant weight
    ph = _row(R["phase3_posthoc_constant_weight"], cost_bp=cm)
    M.add("PhW", num(ph["w_const"]))
    M.add("PhWHist", num(ph["w_hist_mean"]))
    M.add("PhOlsMinusConst", num(ph["cer_forecast_minus_const"]))
    M.add("PhOlsMinusConstLo", num(ph["cer_fc_lo"]))
    M.add("PhOlsMinusConstHi", num(ph["cer_fc_hi"]))
    M.add("PhConstMinusHm", num(ph["cer_const_minus_hist_mean"]))
    M.add("PhConstMinusHmLo", num(ph["cer_const_lo"]))
    M.add("PhConstMinusHmHi", num(ph["cer_const_hi"]))
    # subperiods and regimes
    s = R["phase3_subperiods"].set_index("period")
    for k, n in (("before 2008", "Pre"), ("2008 to 2014", "Gfc"), ("2015 onward", "Post"), ("2020 onward", "Covid")):
        M.add(f"Sub{n}PanelRsq", num(s.loc[k, "panel_r2os"], 2, True))
        M.add(f"Sub{n}PanelCwP", num(s.loc[k, "panel_cw_p"], 3))
        M.add(f"Sub{n}MktRsq", num(s.loc[k, "market_r2os"], 2, True))
        M.add(f"Sub{n}RotAlpha", num(s.loc[k, "rot_alpha"]))
        M.add(f"Sub{n}RotAlphaT", num(s.loc[k, "rot_alpha_t"]))
    M.add("SubMinPanelCwP", num(s.drop(index="full")["panel_cw_p"].min(), 2))
    g = R["phase3_regimes"].set_index("regime")
    M.add("RecMonths", str(int(g.loc["recession", "n_months"])))
    M.add("RecPanelRsq", num(g.loc["recession", "panel_r2os"], 2, True))
    M.add("ExpPanelRsq", num(g.loc["expansion", "panel_r2os"], 2, True))
    M.add("RecRotMean", num(g.loc["recession", "rot_mean"]))
    M.add("RecMktRsq", num(g.loc["recession", "market_r2os"], 2, True))
    # robustness
    rb = R["phase3_robustness"].iloc[1:]
    best = rb.loc[rb["panel_cw_p"].idxmin()]
    M.add("RobBestPanelP", num(best["panel_cw_p"], 3))
    M.add("RobBestVariant", ROB[best["variant"]].lower().replace("10-k", "10-K"))
    M.add("RobBestInd", str(int(best["n_industries"])))
    M.add("RobMaxRotAlpha", num(rb["rot_alpha"].max()))
    M.add("RobAllSlopesNeg", "all" if (R["phase3_robustness"]["panel_slope"] < 0).all() else "not all")


def build(out: Path, cfg: dict, bw: pd.DataFrame, M: Macros):
    R = load(out)
    T, F = out / "tables", out / "figures"
    table_criteria(R, cfg, T / "criteria.tex")
    table_rotation(R, cfg, T / "rotation.tex")
    table_forecasts(R, cfg, T / "forecasts.tex")
    table_timing(R, cfg, T / "timing.tex")
    table_posthoc(R, cfg, T / "posthoc_constant_weight.tex")
    table_subperiods(R, cfg, T / "subperiods.tex")
    table_robustness(R, cfg, T / "robustness.tex")
    fig_oos(R, out, F / "fig_oos.pdf", bw)
    fig_rotation(R, cfg, F / "fig_rotation.pdf", bw)
    fig_ml(R, F / "fig_ml.pdf")
    fig_lm(R, F / "fig_lm.pdf", bw)
    macros(M, R, cfg)
    return R
