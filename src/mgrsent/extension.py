"""Phases 2 and 3 end to end (run_all.py --phase2). Writes results/phase2_*.csv, results/phase3_*.csv and adds
criteria (a) and (b) to results/criteria.json. Decisions: config.yaml `phase2` (committed 6b1a739).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, lm_tone as lt, panel as pn, phase2 as p2, phase3 as p3, text

log = logging.getLogger(__name__)


def _save(df: pd.DataFrame, path: Path, **kw):
    df.to_csv(path, **({"index": False} | kw))


def lm_docs(fil_main: pd.DataFrame, counts: pd.DataFrame, raw: Path, cfg: dict) -> pd.DataFrame | None:
    """MD&A sample from the local archives, FinBERT and dictionary tone (cached in data/raw/sraf/derived)."""
    sraf = raw / "sraf"
    c = counts.drop_duplicates("acc").set_index("acc")
    mw = fil_main["acc"].map(c["mdna_words"])
    eligible = pd.Series((mw >= cfg["fidelity_variants"]["mdna_min_words"]).values, index=fil_main.index)
    sample = lt.draw_sample(fil_main, cfg, cfg["seed"], eligible)
    D = text.load_dictionary(sraf / "Loughran-McDonald_MasterDictionary_1993-2025.csv")
    ext = lt.extract_sample(sample, sraf, sraf / "mdna", D, cfg["fidelity_variants"]["mdna_min_words"])
    scores = lt.score(sample, sraf / "mdna", sraf / "derived" / "finbert_scores.csv", cfg["lm"]["model"], D)
    ch = sample[sample["chosen"]].merge(scores, on="acc", how="left")
    main_tone = fil_main.drop_duplicates("acc").set_index("acc")
    ch["main_tone"] = ch["acc"].map((main_tone["n_pos"] - main_tone["n_neg"]) / main_tone["n_words"])
    log.info("LM sample: %d chosen, %d with MD&A text, %d scored", len(ch), int(ext["ok"].sum()),
             int(ch["finbert_tone"].notna().sum()))
    return ch


def lm_correction(out: Path, rm: pd.Series, rf: pd.Series, cfg: dict) -> pd.DataFrame:
    """Before/after the seasonal-adjustment correction, from the saved document scores (phase2_lm_documents.csv),
    so this step gives the same numbers inside --phase2 and when run on its own."""
    docs = pd.read_csv(out / "phase2_lm_documents.csv", dtype={"acc": str})
    docs["ym"] = pd.PeriodIndex(docs["ym"], freq="M")
    res = p2.lm_correction(docs, rm, rf, cfg)
    _save(res, out / "phase2_lm_correction.csv")
    return res


def run(filings: pd.DataFrame, gw: pd.DataFrame, bw: pd.DataFrame, raw: Path, out: Path, cfg: dict,
        n_jobs: int = -1) -> dict:
    ff48, fac = data.load_ff48(raw), data.load_factors(raw)
    rm, rf = fac["Mkt-RF"], fac["RF"]
    counts = text.load_counts(raw / "sraf", cfg)
    if counts is None:
        raise RuntimeError("Phase 2 needs the word counts of all ten SRAF cleaned archives (1993-2025)")
    fil = pn.phase2_filings(filings, counts, cfg, cfg["phase2"]["text_base"])
    fil_sraf = pn.phase2_filings(filings, None, cfg, cfg["phase2"]["text_base_robust"])
    log.info("Phase 2 filings (main text base): %d", len(fil))

    # ------------------------------------------------ main specification
    ev = p2.evaluate(fil, ff48, fac, cfg)
    ca, cb = p2.criteria(ev, cfg)
    log.info("Criterion (a): %s", ca)
    log.info("Criterion (b): %s", cb)
    for k in ("market", "panel", "rotation"):
        _save(ev[k], out / f"phase2_{k}.csv")
    unadj = pn.market_index(fil, p2.months_of(cfg), cfg, seasonal=False)["level"].rename("level_unadjusted")
    ev["market_index"].join(unadj).to_csv(out / "phase2_market_index.csv", index_label="month")
    for k, v in ev["industry_index"].items():
        v.to_csv(out / f"phase2_industry_{k}.csv", index_label="month")
    ev["panel_fc_detrended"].to_csv(out / "phase2_panel_forecasts.csv", index=False)
    pd.concat({k: ev[f"market_fc_{k}"] for k in ("detrended", "level")}, names=["pred", "t"]).to_csv(
        out / "phase2_market_forecasts.csv")
    ev["rotation_returns"][("detrended", cfg["costs"]["main_bp"])].to_csv(out / "phase2_rotation_returns.csv",
                                                                         index_label="month")
    ev["rotation_weights_detrended"].to_csv(out / "phase2_rotation_weights.csv", index_label="month")

    # ------------------------------------------------ ML (detrended sentiment; level = robustness run)
    mlr = p2.run_ml(ev["market_index"]["z"], gw, rm, cfg, n_jobs)
    mll = p2.run_ml(ev["market_index"]["z_level"], gw, rm, cfg, n_jobs)
    _save(mlr["table"], out / "phase2_ml.csv")
    _save(mll["table"], out / "phase2_ml_level_robustness.csv")
    pd.concat(mlr["tuning"], names=["model", "i"]).to_csv(out / "phase2_ml_tuning.csv")
    shap = {k: v.abs().mean() for k, v in mlr["shap"].items() if v is not None}
    pd.DataFrame(shap).to_csv(out / "phase2_ml_shap_mean_abs.csv", index_label="feature")
    pd.concat(mlr["forecasts"], names=["model", "t"]).to_csv(out / "phase2_ml_forecasts.csv")

    # ------------------------------------------------ language-model index
    lm = {}
    docs = lm_docs(fil, counts, raw, cfg)
    if docs is not None and docs["finbert_tone"].notna().any():
        _save(docs, out / "phase2_lm_documents.csv")
        L = p2.lm_indices(docs, cfg)
        L["level"].to_csv(out / "phase2_lm_index.csv", index_label="month")
        rows, fcs = [], {}
        for col in L["z"].columns:
            row, fc = p2.market_tests(L["z"][col], rm, rf, cfg)
            rows.append({"index": col, **row})
            fcs[col] = fc
        lmt = pd.DataFrame(rows)
        dm = p2.diebold_mariano(fcs["finbert_tone"], fcs["lm_tone"], cfg["success_criteria"]["nw_lags"])
        d = docs.dropna(subset=["finbert_tone", "lm_tone", "main_tone"])
        val = {"n_docs": len(d), "corr_doc_finbert_lm_same_mdna": float(d["finbert_tone"].corr(d["lm_tone"])),
               "corr_doc_finbert_main": float(d["finbert_tone"].corr(d["main_tone"])),
               "corr_doc_lm_mdna_main": float(d["lm_tone"].corr(d["main_tone"])),
               "corr_index_finbert_lm": float(L["level"]["finbert_tone"].corr(L["level"]["lm_tone"])),
               "corr_index_finbert_full_market": float(L["level"]["finbert_tone"].corr(ev["market_index"]["level"])),
               "dm_finbert_vs_lm": dm}
        _save(lmt, out / "phase2_lm.csv")
        pd.concat(fcs, names=["index", "t"]).to_csv(out / "phase2_lm_forecasts.csv")
        (out / "phase2_lm_validation.json").write_text(json.dumps(val, indent=2) + "\n")
        lm_correction(out, rm, rf, cfg)
        lm = {"table": lmt, "forecasts": fcs, "validation": val}

    # ------------------------------------------------ Phase 3: timing, subperiods, regimes, robustness
    fcs = {"sentiment (detrended)": ev["market_fc_detrended"], "sentiment (level)": ev["market_fc_level"]}
    fcs.update({f"ML {k}": v for k, v in mlr["forecasts"].items()})
    fcs.update({f"LM {k}": v for k, v in lm.get("forecasts", {}).items()})
    _save(p3.timing_table(fcs, rm, rf, cfg), out / "phase3_timing.csv")
    # post hoc (requested after the Phase 3 summary): OLS timing gain against its own average equity exposure
    _save(p3.constant_weight_diagnostic(mlr["forecasts"]["ols"], rm, rf, cfg), out / "phase3_posthoc_constant_weight.csv")
    rot = ev["rotation_returns"][("detrended", cfg["costs"]["main_bp"])]
    _save(p3.subperiods(ev["market_fc_detrended"], ev["panel_fc_detrended"], rot, fac, rm, rf, cfg),
          out / "phase3_subperiods.csv")
    _save(p3.regimes(ev["market_fc_detrended"], ev["panel_fc_detrended"], rot, bw["recess"]), out / "phase3_regimes.csv")
    main_bp = [cfg["costs"]["main_bp"]]
    rows = [p3.robustness_row("main: main document, form-adjusted, detrended, equal weights", ev, cfg),
            p3.level_row(ev, cfg)]
    variants = [("text base: SRAF summary counts", dict(fil=fil_sraf)),
                ("firm tone weighted by dictionary words", dict(fil=fil, weight="n_words")),
                ("10-K forms only (no form adjustment needed)", dict(fil=fil[fil["is_10k"]], seasonal=False)),
                ("10-K and 10-Q, no form-type adjustment", dict(fil=fil, seasonal=False))]
    for name, kw in variants:
        e = p2.evaluate(kw.pop("fil"), ff48, fac, cfg, costs=main_bp, **kw)
        rows.append(p3.robustness_row(name, e, cfg))
        log.info("Robustness %s done", name)
    _save(pd.DataFrame(rows), out / "phase3_robustness.csv")

    crit = json.loads((out / "criteria.json").read_text())
    crit.update({"primary_statistical": ca, "economic": cb, "industries": ev["industries"]})
    (out / "criteria.json").write_text(json.dumps(crit, indent=2) + "\n")
    return {"eval": ev, "ml": mlr, "ml_level": mll, "lm": lm, "criteria": (ca, cb)}
