"""Fidelity fix (Justin, 2026-12-04): variants of the filings-only index, selected only by their correlation with
the authors' published index over 2003:01-2014:12. No return enters this module.

The grid is fixed in config.yaml (`fidelity_variants`, committed in 5a254a4 before any correlation was computed).
Every variant keeps the paper's formula (pos - neg) / dictionary words, equal weights across filings, the trailing
4-month count-weighted average and the FF48 exclusion of financials and utilities. Diagnostics outside the grid
(not selectable) are reported alongside.
"""
from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd

from . import index as ix

log = logging.getLogger(__name__)
SB = ("10KSB", "10KSB40", "10QSB")


def filing_table(filings: pd.DataFrame, counts: pd.DataFrame | None) -> pd.DataFrame:
    """SRAF summary filings merged with our text counts (by accession number); text columns NaN when missing."""
    if counts is None:
        return filings.copy()
    c = counts.drop(columns=[x for x in ("date", "cik", "form") if x in counts.columns]).drop_duplicates("acc")
    return filings.merge(c, on="acc", how="left")


def universe(f: pd.DataFrame, cfg: dict, kind: str, forms: str) -> pd.DataFrame:
    fv = cfg["fidelity_variants"]
    out = f[~f["ffind"].isin(cfg["data"]["exclude_ffind_market"])]
    if forms == "without_sb":
        out = out[~out["form"].isin(SB)]
    if kind == "operating":
        sic = out["sic"]
        out = out[(sic > 0) & ~sic.between(9990, 9999) & (out["n_words"] >= fv["operating_min_words"])]
    return out


def tone_columns(text: str, dictionary: str) -> tuple[str, str, str]:
    if text == "sraf_summary":
        return "n_words", "n_pos", "n_neg"
    d = "cur" if dictionary == "current" else "11"
    return f"{text}_words", f"{text}_pos_{d}", f"{text}_neg_{d}"


def variant_index(f: pd.DataFrame, months: pd.PeriodIndex, ma: int, w: str, p: str, n: str,
                  weight: str | None = None, centred: bool = False, tone=None) -> tuple[pd.Series, int]:
    g = f[f[w] > 0] if w in f.columns else f
    g = g[g[w].notna()].copy()
    g["_t"] = (g[p] - g[n]) / g[w] if tone is None else tone(g)
    s, wt, c = ix.monthly_sums(g, months, "_t", weight=weight)
    if centred:                                     # diagnostic only: months t-2..t+1 (uses one future month)
        S, N = s["all"].rolling(ma, center=True).sum(), wt["all"].rolling(ma, center=True).sum()
    else:
        S, N = s["all"].rolling(ma, min_periods=ma).sum(), wt["all"].rolling(ma, min_periods=ma).sum()
    return S / N, len(g)


def run(filings: pd.DataFrame, counts: pd.DataFrame | None, jlmz: pd.Series, cfg: dict) -> dict:
    fv, ma = cfg["fidelity_variants"], cfg["index"]["ma_months"]
    months = pd.period_range("1994-01", cfg["data"]["last_filing_month"], freq="M")
    sa, sb_ = fv["selection_window"]
    va, vb = fv["validation_window"]
    f = filing_table(filings, counts)
    have_text = counts is not None
    if have_text:
        f.loc[f["mdna_words"] < fv["mdna_min_words"], [c for c in f.columns if c.startswith("mdna_")
                                                       and c != "mdna_found"]] = np.nan
    in_sel = (f["ym"] >= pd.Period(sa, "M")) & (f["ym"] <= pd.Period(sb_, "M"))

    def corr(x, a, b):
        d = pd.concat([x, jlmz], axis=1).loc[a:b].dropna()
        return float(d.corr().iloc[0, 1]), len(d)

    rows, series = [], {}
    grid = itertools.product(fv["text"], fv["dictionary"], fv["forms"], fv["universe"])
    for text, dic, forms, uni in grid:
        if text == "sraf_summary" and dic != "current":
            continue
        if text != "sraf_summary" and not have_text:
            continue
        w, p, n = tone_columns(text, dic)
        u = universe(f, cfg, uni, forms)
        x, _ = variant_index(u, months, ma, w, p, n)
        name = f"{text}|{dic}|{forms}|{uni}"
        cs, ns = corr(x, sa, sb_)
        cv, nv = corr(x, va, vb)
        sel = u[(u["ym"] >= pd.Period(sa, "M")) & (u["ym"] <= pd.Period(sb_, "M")) & u[w].notna() & (u[w] > 0)]
        rows.append({"variant": name, "text": text, "dictionary": dic, "forms": forms, "universe": uni,
                     "selectable": True, "corr_sel": cs, "n_sel": ns, "corr_val": cv, "n_val": nv,
                     "n_filings_sel": len(sel), "n_ciks_sel": sel["cik"].nunique(),
                     "words_10k": float(sel.loc[sel["is_10k"], w].mean()),
                     "words_10q": float(sel.loc[~sel["is_10k"], w].mean())})
        series[name] = x
    res = pd.DataFrame(rows)
    best = res.loc[res["corr_sel"].idxmax()]
    log.info("Fidelity variant selected: %s (corr %.3f)", best["variant"], best["corr_sel"])

    # ---------------------------------------------- diagnostics (not selectable), on the selected variant
    text, dic, forms, uni = best["variant"].split("|")
    w, p, n = tone_columns(text, dic)
    u = universe(f, cfg, uni, forms)
    diag = {
        "centred moving average (uses month t+1)": variant_index(u, months, ma, w, p, n, centred=True)[0],
        "(pos - neg) / (pos + neg)": variant_index(u, months, ma, w, p, n,
                                                   tone=lambda g: (g[p] - g[n]) / (g[p] + g[n]).replace(0, np.nan))[0],
        "weighted by dictionary words": variant_index(u, months, ma, w, p, n, weight=w)[0],
        "firm tone winsorised 1/99 within month": variant_index(
            u, months, ma, w, p, n, tone=lambda g: ((g[p] - g[n]) / g[w]).groupby(g["ym"]).transform(
                lambda s: s.clip(s.quantile(0.01), s.quantile(0.99))))[0],
    }
    for k, x in diag.items():
        cs, ns = corr(x, sa, sb_)
        cv, nv = corr(x, va, vb)
        res.loc[len(res)] = {"variant": f"diagnostic: {k}", "text": text, "dictionary": dic, "forms": forms,
                             "universe": uni, "selectable": False, "corr_sel": cs, "n_sel": ns, "corr_val": cv,
                             "n_val": nv}
    coverage = {}
    if have_text:
        s = f[in_sel & ~f["ffind"].isin(cfg["data"]["exclude_ffind_market"])]
        t = s[s["whole_words"].notna()]
        coverage = {"filings_sel": int(len(s)), "with_text": int(len(t)), "with_mdna": int(s["mdna_words"].notna().sum()),
                    "corr_whole_vs_sraf_words": float(np.corrcoef(t["whole_words"], t["n_words"])[0, 1]),
                    "median_ratio_whole_to_sraf_words": float((t["whole_words"] / t["n_words"]).median()),
                    "median_ratio_main_to_whole_words": float((t["main_words"] / t["whole_words"]).median()),
                    "corr_whole_tone_vs_sraf_tone": float(np.corrcoef(
                        (t["whole_pos_cur"] - t["whole_neg_cur"]) / t["whole_words"],
                        (t["n_pos"] - t["n_neg"]) / t["n_words"])[0, 1])}
    return {"table": res, "series": pd.DataFrame(series), "selected": best["variant"],
            "selected_series": series[best["variant"]], "coverage": coverage}
