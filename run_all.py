"""Reproduce every table, figure and number in the manuscript.

    python run_all.py              # downloads missing raw data on the first run, then reads data/raw/
    python run_all.py --refresh    # re-download all raw data (results may change if sources were revised)

Phase 1: faithful replication over the paper's window (authors' published index, then our filings-only index).
No API keys and no FactSet are needed for these steps.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mgrsent import data, fidelity as fdl, index as ix, paper as P, replication as rep, report as rp, text  # noqa: E402

log = logging.getLogger("mgrsent")
PRED = {"ms": "Auth", "fs": "Fs", "fsp": "Fsp", "fsn": "Fsn", "bw": "Bw", "hjtz": "Hjtz", "fs_noSB": "FsNoSB",
        "fs_10k": "FsTenK", "fs_all48": "FsAll", "fs_words": "FsWords", "fs_sel": "FsSel"}
MAIN = ("ms", "fs", "fs_sel")
LAB = {"sraf_summary": "SRAF summary counts", "whole": "whole filing", "main": "main document without exhibits",
       "mdna": "MD\\&A only", "current": "current LM lists", "lm2011": "2011 LM lists",
       "with_sb": "with SB forms", "without_sb": "without SB forms", "ff48_ex_fin_util": "all filers ex fin./util.",
       "operating": "operating filers (2,000+ words, valid SIC)"}


def variant_text(v: str) -> str:
    return ", ".join(LAB[x] for x in v.split("|"))
HW = {1: "One", 3: "Three", 6: "Six", 9: "Nine", 12: "Twelve", 24: "TwentyFour", 36: "ThirtySix"}


def pct(x, d=2):
    return rp.num(x, d, pct=True)


def preregistration_commit() -> tuple[str, str]:
    """The first commit from which the success_criteria block of config.yaml is identical to the current one
    (short hash, commit date). Read from git, so the manuscript cites what the history shows."""
    import subprocess
    cur = yaml.safe_load((ROOT / "config.yaml").read_text())["success_criteria"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    try:
        revs = git("log", "--reverse", "--format=%h %ad", "--date=format:%-d %B %Y %H:%M", "--", "config.yaml")
    except (OSError, subprocess.CalledProcessError):
        return "n/a", "n/a"
    for line in revs.splitlines():
        h, d = line.split(" ", 1)
        if yaml.safe_load(git("show", f"{h}:config.yaml")).get("success_criteria") == cur:
            return h, d
    return "n/a", "n/a"


def correction_row(out: Path, cfg: dict) -> list[tuple[str, str, str]]:
    """Form-type adjustment and its correction after the Phase 3 review (2026-12-05), before/after values from
    results/phase2_lm_correction.csv (written by the --phase2 run)."""
    f = out / "phase2_lm_correction.csv"
    if not f.exists():
        return []
    d = pd.read_csv(f).set_index(["index", "version"])
    lab = {"finbert_tone": "FinBERT", "lm_tone": "lexicon, identical MD\\&A", "main_tone": "principal-document sentiment"}
    vals = "; ".join(f"{v} {pct(d.loc[(k, 'before'), 'r2os'])}\\% ({rp.num(d.loc[(k, 'before'), 'cw_p'], 3)}) $\\to$ "
                     f"{pct(d.loc[(k, 'after'), 'r2os'])}\\% ({rp.num(d.loc[(k, 'after'), 'cw_p'], 3)})"
                     for k, v in lab.items())
    r = d.iloc[0]
    sc = cfg["index"]
    return [("Form-type adjustment (long sample)", "None.",
             f"Yearly-form tone minus the trailing {sc['seasonal_window']}-month annual-minus-quarterly gap. "
             "Corrected after review: while no gap existed, the tone of each filing was missing and counted as zero. "
             "Now: Quarterly filings retain their tone while annual filings without gaps are excluded. The changes "
             f"are only for the MD\\&A sample indices ({int(r['months_changed'])} months: "
             f"{pd.Period(r['first_changed'], 'M').strftime('%B %Y')} to "
             f"{pd.Period(r['last_changed'], 'M').strftime('%B %Y')}). The market and industry indices and criteria "
             "(a) and (b) were the same as in the previous run (\\texttt{results/reproducibility\\_check.csv}). "
             "$R^2_{OS}$ ($p$), prior $\\to$ subsequent: "
             f"{vals}.")]


def deviations(res: dict, cfg: dict, fid: dict) -> list[tuple[str, str, str]]:
    c = res["counts"]
    ins, oos = res["insample"], res["oos"]
    u1 = rp._get(ins, pred="ms", window="update", h=1)
    uo = rp._get(oos, pred="ms", window="update", h=1)
    cr = res["corr"]["paper"]
    return [
        ("Index vintage", "JFE index 2003 to 2014: equal-weighted $S^{MS}=0.5S^{CC}+0.5S^{FS}$ (Eq.~1); not published.",
         "The authors' published index is their 2019 update (2003 to 2017, more conference calls, regression-based "
         "weights). Our code reproduces the update note with it: $h=1$ slope "
         f"{rp.num(u1['beta'])} (note: {rp.num(P.UPDATE_RC[1][2])}), $R^2$ {pct(u1['r2'])}\\% "
         f"({rp.num(P.UPDATE_RC[1][4])}\\%), $R^2_{{OS}}$ {pct(uo['r2os'])}\\% ({rp.num(P.UPDATE_OOS[1][0])}\\%). "
         "It is the fidelity benchmark, as the article's own index is not published."),
        ("Conference calls", "Factiva FD Wire, 113,570 calls, 5,859 firms; $S^{CC}$ is half of $S^{MS}$.",
         "None: earnings-call transcripts require a commercial licence, so the index uses public filings only. It is "
         "the filings-only analogue of $S^{FS}$ (the paper's Table 4A)."),
        ("Text and dictionary", "Own parse of full 10-K/10-Q text (Li 2008, 2010), Loughran and McDonald (2011) lists, "
         "tone $=(\\text{pos}-\\text{neg})/\\text{words}$.",
         "SRAF 10X Summaries (Stage One parse of the full filing) and the current LM lists (Master Dictionary "
         "from 1993 to 2025); the denominator counts dictionary words. Same formula, no negation modifier. "
         "This pre-registered index is the one tested by criterion (c)."),
        ("Index construction (fidelity fix, post hoc)", "As above.",
         f"{len(fid['table'][fid['table']['selectable']])} pre-specified variants (text section, word-list vintage, "
         "SB forms, universe) built from SRAF counts and from our counts of the SRAF cleaned filings; chosen only by "
         "correlation with the authors' index over 2003 to 2014, never by returns (annex). Chosen: "
         f"{variant_text(fid['selected'])} (correlation {rp.num(fid['table'].set_index('variant').loc[fid['selected'], 'corr_sel'])}, "
         f"pre-registered index {rp.num(fid['table'].set_index('variant').loc['sraf_summary|current|with_sb|ff48_ex_fin_util', 'corr_sel'])}). "
         "Its fidelity test was run once and is reported whatever the result."),
        ("Firm universe", "The dataset includes 264,335 filings and 10,414 Compustat firms with positive total assets "
         "(excluding financial and utilities sectors) from 2003 to 2014.",
         f"All EDGAR submitters, except FF48 sectors 31 and 44 to 47 by header SIC: {c['n_filings']:,} submissions from "
         f"{c['n_ciks']:,} registrants ({c['n_filings_noSB']:,} and {c['n_ciks_noSB']:,} excluding SB forms). "
         "No Compustat filter; originals only; co-registrant duplicates dropped."),
        ("Form types", "Form 10-K and 10-Q (small-business forms not mentioned).",
         "Forms 10-K, 10-K405, 10-KT, 10-Q, 10-KSB and 10-QSB. The move by small companies from 10-KSB and 10-QSB "
         "to 10-K and 10-Q in 2008 and 2009 makes excluding the small-business forms harmful to the sample during "
         "the crisis."),
        ("Aggregation", "Four-month moving average of monthly mean tone aggregation, standardised and weighted by "
         "file counts.",
         "Trailing window of uniform length from $t-3$ to $t$ (document does not say trailing or centred). A "
         "univariate forecast is invariant to recursive normalisation. Out of sample, slopes are re-estimated each "
         "month."),
        ("Returns and predictors", "S\\&P 500 return including dividends, minus the T-bill (Goyal website, 2015 edition).",
         "Same definition in the 2025 Goyal edition. Our mean excess return over the window is "
         f"{rp.num(rp._get(ins, pred='fs', window='paper', h=1)['alpha'])}\\% (paper: {rp.num(P.TABLE2[1][0])}\\%)."),
        ("Benchmarks", "$S^{BW}$ and $S^{HJTZ}$ to 2014 from Guofu Zhou's website.",
         "Current vintages (BW March 2026, HJTZ to 2023), re-estimated on longer samples: their correlation is "
         f"{rp.num(cr.loc['bw', 'hjtz'])} (paper: {rp.num(P.TABLE1[('bw', 'hjtz')])}). No criterion uses MCS, CBC or FEARS."),
        ("Inference", "Newey-West $t$ (lags not stated); wild-bootstrap $p$-values (untabulated).",
         f"Newey-West lags $=h$; wild bootstrap of Huang et al.\\ (2015), {cfg['replication']['wild_bootstrap_reps']:,} draws; "
         "$h$-month returns are sums of monthly excess returns inside the window; Clark-West with ordinary "
         "standard errors for $h=1$ and Newey-West ($h$ lags) for $h>1$."),
        ("Market timing", "$\\gamma=5$, weight in $[0,1.5]$, 60-month variance, 50 bp costs (application not stated); "
         "market Sharpe $-0.02$.",
         "Same; costs per unit of change in the equity weight after drift. The paper's market Sharpe ratio of "
         "$-0.02$ appears to be mislabelled: it matches our historical-mean strategy "
         f"({rp.num(rp._get(oos, pred='fs', window='paper')['sharpe_bench_0'])}), while buy and hold has "
         f"{rp.num(res['market_sharpe'])}."),
    ]


def macros_phase1(M: rp.Macros, res: dict, cfg: dict, fid: dict | None = None):
    ins, oos, reg = res["insample"], res["oos"], res["regimes"]
    for k, n in PRED.items():
        if k not in set(ins["pred"]):
            continue
        i = rp._get(ins, pred=k, window="paper", h=1)
        o = rp._get(oos, pred=k, window="paper")
        M.add(f"{n}IsBeta", rp.num(i["beta"]))
        M.add(f"{n}IsT", rp.num(i["t_beta"]))
        M.add(f"{n}IsRsq", pct(i["r2"]))
        M.add(f"{n}OosRsq", pct(o["r2os"]))
        M.add(f"{n}Cw", rp.num(o["cw"]))
        M.add(f"{n}CwP", rp.num(o["cw_p"], 3))
        M.add(f"{n}CerGain", rp.num(o["cer_0"]))
        M.add(f"{n}CerGainFifty", rp.num(o["cer_50"]))
        M.add(f"{n}CerGainTen", rp.num(o["cer_10"]))
        M.add(f"{n}Sharpe", rp.num(o["sharpe_0"]))
        M.add(f"{n}SharpeFifty", rp.num(o["sharpe_50"]))
        if k in MAIN:
            M.add(f"{n}IsBootP", rp.num(i["p_boot"], 3))
            M.add(f"{n}IsAlpha", rp.num(i["alpha"]))
            M.add(f"{n}OosRsqRec", pct(o["r2os_rec"], 1))
            M.add(f"{n}OosRsqExp", pct(o["r2os_exp"]))
            g = rp._get(reg, pred=k)
            for rg in ("rec", "exp", "high", "low"):
                M.add(f"{n}IsRsq{rg.capitalize()}", pct(g[rg]))
            for h, hw in HW.items():
                if h == 1:
                    continue
                ih = rp._get(ins, pred=k, window="paper", h=h)
                M.add(f"{n}IsBeta{hw}", rp.num(ih["beta"]))
                M.add(f"{n}IsT{hw}", rp.num(ih["t_beta"]))
                M.add(f"{n}IsRsq{hw}", pct(ih["r2"], 1))
            for h in (1, 3, 6, 12):
                iu = rp._get(ins, pred=k, window="update", h=h)
                ou = rp._get(oos, pred=k, window="update", h=h)
                M.add(f"{n}UpdBeta{HW[h]}", rp.num(iu["beta"]))
                M.add(f"{n}UpdT{HW[h]}", rp.num(iu["t_beta"]))
                M.add(f"{n}UpdRsq{HW[h]}", pct(iu["r2"]))
                M.add(f"{n}UpdOosRsq{HW[h]}", pct(ou["r2os"]))
                M.add(f"{n}UpdCw{HW[h]}", rp.num(ou["cw"]))
    # paper numbers used in the text
    M.add("PaperIsBeta", rp.num(P.TABLE2[1][2]))
    M.add("PaperIsT", rp.num(P.TABLE2[1][3]))
    M.add("PaperIsRsq", rp.num(P.TABLE2[1][4]))
    M.add("PaperFsIsBeta", rp.num(P.TABLE4A["fs"][0]))
    M.add("PaperFsIsT", rp.num(P.TABLE4A["fs"][1]))
    M.add("PaperFsIsRsq", rp.num(P.TABLE4A["fs"][2]))
    M.add("PaperOosRsq", rp.num(P.TABLE9["ms"][0]))
    M.add("PaperCw", rp.num(P.TABLE9["ms"][1]))
    M.add("PaperCerGain", rp.num(P.TABLE10["ms"][0]))
    M.add("PaperSharpe", rp.num(P.TABLE10["ms"][1]))
    M.add("PaperCorrMsFs", rp.num(P.TABLE1[("ms", "fs")]))
    M.add("PaperCerGainFifty", rp.num(P.TABLE10["ms"][2]))
    M.add("UpdNoteBeta", rp.num(P.UPDATE_RC[1][2]))
    M.add("UpdNoteRsq", rp.num(P.UPDATE_RC[1][4]))
    M.add("UpdNoteEwRsq", rp.num(P.UPDATE_EW[1][4]))
    M.add("UpdNoteOosRsq", rp.num(P.UPDATE_OOS[1][0]))
    M.add("UpdNoteCw", rp.num(P.UPDATE_OOS[1][1]))
    c, cr = res["counts"], res["corr"]
    M.add("NFilings", f"{c['n_filings']:,}".replace(",", "{,}"))
    M.add("NRegistrants", f"{c['n_ciks']:,}".replace(",", "{,}"))
    M.add("CorrAuthFs", rp.num(cr["paper"].loc["ms", "fs"]))
    M.add("CorrAuthFsUpd", rp.num(cr["update"].loc["ms", "fs"]))
    M.add("CorrAuthBw", rp.num(cr["paper"].loc["ms", "bw"]))
    M.add("MarketSharpeBH", rp.num(res["market_sharpe"]))
    M.add("BenchSharpe", rp.num(rp._get(oos, pred="fs", window="paper")["sharpe_bench_0"]))
    cc = res["criterion_c"]
    M.add("FidelityMet", "met" if cc["met"] else "not met")
    M.add("FidelityAlpha", rp.num(cc["threshold_p"]))
    cr2 = res.get("criterion_c_rerun")
    if cr2 is not None:
        M.add("FidelityRerunMet", "met" if cr2["met"] else "not met")
        M.add("CorrAuthFsSel", rp.num(res["corr"]["paper"].loc["ms", "fs_sel"]))
        M.add("CorrAuthFsSelUpd", rp.num(res["corr"]["update"].loc["ms", "fs_sel"]))
    if fid is not None:
        T = fid["table"]
        M.add("NVariants", str(int(T["selectable"].sum())))
        M.add("VariantMaxAbsCorrVal", rp.num(T.loc[T["selectable"], "corr_val"].abs().max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--phase2", action="store_true",
                    help="also run Phase 2 (long sample, industry panel, rotation, ML); gated on Justin's approval "
                         "of the Phase 1 fidelity result")
    args = ap.parse_args()
    out = ROOT / "results"
    for d in (out, out / "tables", out / "figures", out / "cache"):
        d.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", mode="w"), logging.StreamHandler()])
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    raw = ROOT / "data" / "raw"
    log.info("Python %s, pandas %s, numpy %s", platform.python_version(), pd.__version__, np.__version__)
    data.download_all(raw, refresh=args.refresh)   # DataError if a raw file is missing or differs from the manifest

    filings = data.load_filings(raw, cfg["data"]["forms"], out / "cache")
    gw, bw, pls, jlmz = data.load_goyal(raw), data.load_bw(raw), data.load_pls(raw), data.load_jlmz(raw)
    log.info("Filings: %d (forms %s)", len(filings), ",".join(cfg["data"]["forms"]))

    # ------------------------------------------------ Phase 1
    # fidelity fix: variants chosen only by correlation with the authors' index (no returns)
    counts = text.load_counts(raw / "sraf", cfg, text.FIDELITY_ARCHIVES)
    fid = fdl.run(filings, counts, jlmz, cfg)
    fid["table"].to_csv(out / "fidelity_variants.csv", index=False)
    (out / "fidelity_text_coverage.json").write_text(json.dumps(fid["coverage"], indent=2) + "\n")
    rp.table_fidelity_variants(fid, out / "tables" / "fidelity_variants.tex")
    # the fidelity test of the chosen variant runs only when the whole pre-specified grid could be built
    res = rep.run(filings, gw, bw, pls, jlmz, cfg, fs_sel=fid["selected_series"] if counts is not None else None)
    res["insample"].to_csv(out / "phase1_insample.csv", index=False)
    res["oos"].to_csv(out / "phase1_oos.csv", index=False)
    res["regimes"].to_csv(out / "phase1_regimes.csv", index=False)
    pd.concat(res["corr"], names=["window", "pred"]).to_csv(out / "phase1_correlations.csv")
    res["indices"].to_csv(out / "market_indices_monthly.csv", index_label="month")
    pd.concat({k: v for k, v in res["forecasts"].items()}, names=["pred", "t"]).to_csv(out / "phase1_forecasts.csv")
    # Phase 1 keys are rewritten; Phase 2/3 keys (written by extension.run) are kept when Phase 2 is not rerun
    crit = json.loads((out / "criteria.json").read_text()) if (out / "criteria.json").exists() else {}
    crit.update({"fidelity": res["criterion_c"], "fidelity_rerun_post_hoc": res["criterion_c_rerun"],
                 "fidelity_variant_selected": fid["selected"]})
    (out / "criteria.json").write_text(json.dumps(crit, indent=2) + "\n")
    (out / "phase1_counts.json").write_text(json.dumps(res["counts"], indent=2) + "\n")
    rp.table_fidelity(res, out / "tables" / "fidelity.tex")
    rp.table_fidelity_update(res, out / "tables" / "fidelity_update.tex")
    rp.table_fidelity_other(res, out / "tables" / "fidelity_other.tex")
    # post hoc, not pre-registered: the authors' index after the paper's sample (2015:01 to 2017:12)
    pp = rep.post_publication(gw["mkt_sp"], jlmz, cfg)
    pd.DataFrame([pp]).to_csv(out / "phase1_posthoc_post_publication.csv", index=False)
    # ------------------------------------------------ Phases 2 and 3 (only with --phase2; about 2 hours)
    if args.phase2:
        from mgrsent import extension
        extension.run(filings, gw, bw, raw, out, cfg)

    # ------------------------------------------------ tables, figures and macros for the manuscript
    # after --phase2, so that the correction row (Phase 2 output) is included in a fresh run
    rp.table_deviations(deviations(res, cfg, fid) + correction_row(out, cfg), out / "tables" / "deviations.tex")
    from mgrsent import report_ext
    M = rp.Macros()
    macros_phase1(M, res, cfg, fid)
    per = lambda s: s.replace("-", ":")
    M.add("PostPubStart", per(pp["first_target"]))
    M.add("PostPubEnd", per(pp["last_target"]))
    M.add("PostPubN", str(pp["n"]))
    M.add("PostPubRsq", pct(pp["r2os"]))
    M.add("PostPubCwP", rp.num(pp["cw_p"], 3))
    commit, date = preregistration_commit()
    M.add("PreregCommit", f"\\texttt{{{commit}}}")
    M.add("PreregDate", date)
    ic = cfg["index"]
    detr = ix.detrend(res["indices"]["fs_sa"].loc["1997-01":], ic["detrend_months"], ic["detrend_min_sd_obs"],
                      ic["detrend_min_obs"])
    long = None
    if report_ext.available(out):           # Phase 2/3 results present (this run or an earlier --phase2 run)
        report_ext.build(out, cfg, bw, M)
        long = pd.read_csv(out / "phase2_market_index.csv", index_col="month")
        long.index = pd.PeriodIndex(long.index, freq="M")
    else:
        log.warning("Phase 2/3 results missing: run with --phase2 for the full manuscript")
    rp.fig_indices(res, jlmz, bw, detr, out / "figures" / "fig_indices.pdf", long=long)
    M.write(out / "numbers.tex")
    ph = ["% Placeholders shown until run_all.py has produced ../results/numbers.tex. Generated by run_all.py."]
    ph += [f"\\providecommand{{\\{n}}}{{\\textbf{{\\textcolor{{red}}{{??}}}}}}" for n in sorted(M.names)]
    (ROOT / "manuscript").mkdir(exist_ok=True)
    (ROOT / "manuscript" / "numbers_placeholder.tex").write_text("\n".join(ph) + "\n")
    log.info("Fidelity criterion (c), pre-registered: %s", res["criterion_c"])
    log.info("Fidelity rerun, chosen variant (post hoc): %s", res["criterion_c_rerun"])
    log.info("Done in %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
