"""Phase 2 tests on synthetic data: look-ahead (shock everything after T, nothing dated T or earlier changes),
forward-chaining CV, the pre-registered panel forecast formula, the rotation book-keeping and the MD&A sampler."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mgrsent import lm_tone as lt  # noqa: E402
from mgrsent import ml  # noqa: E402
from mgrsent import panel as pn  # noqa: E402

MONTHS = pd.period_range("1997-01", "2012-12", freq="M")
T = pd.Period("2008-06", "M")
CFG = {"index": {"ma_months": 4, "industry_min_filings": 10, "detrend_months": 36, "detrend_min_obs": 24,
                 "detrend_min_sd_obs": 12, "seasonal_window": 36, "seasonal_min_filings": 20},
       "extension": {"index_start": "1997-01"}, "data": {"exclude_ffind_market": [31, 44, 45, 46, 47]},
       "lm": {"per_month": 30, "start": "1998-01", "end": "2001-12"}}


def _panel(seed=0, k=6):
    rng = np.random.default_rng(seed)
    Z = pd.DataFrame(rng.normal(size=(len(MONTHS), k)), index=MONTHS, columns=range(1, k + 1))
    R = pd.DataFrame(rng.normal(0.8, 5, size=(len(MONTHS), k)), index=MONTHS, columns=range(1, k + 1))
    R = R - 0.6 * Z.shift(1).fillna(0)                           # sentiment predicts lower returns
    Z.iloc[:30, 2] = np.nan                                        # an industry entering late
    return R, Z


def _shock(df):
    g = df.copy()
    g.loc[g.index > T] = g.loc[g.index > T] * -3 + 7
    return g


def _filings(seed=0, n=40000):
    rng = np.random.default_rng(seed)
    days = rng.integers(0, (MONTHS[-1].end_time - MONTHS[0].start_time).days, n)
    date = MONTHS[0].start_time + pd.to_timedelta(days, "D")
    nw = rng.integers(2000, 50000, n)
    k = rng.random(n) < 0.25
    return pd.DataFrame({"acc": [f"{i:010d}-00-000000" for i in range(n)], "cik": rng.integers(1, 3000, n),
                         "date": date, "ym": date.to_period("M"), "ffind": rng.integers(1, 49, n), "n_words": nw,
                         "n_pos": rng.binomial(nw, 0.006) + k * (nw * 0.002).astype(int),
                         "n_neg": rng.binomial(nw, 0.016), "form": np.where(k, "10-K", "10-Q"), "is_10k": k})


# ---------------------------------------------------------------- panel
def test_panel_forecasts_use_past_data_only():
    R, Z = _panel()
    a = pn.panel_oos(R, Z, "1997-01", "2003-01", "2012-12").set_index(["t", "industry"])
    b = pn.panel_oos(_shock(R), _shock(Z), "1997-01", "2003-01", "2012-12").set_index(["t", "industry"])
    keep = a.index.get_level_values("t") <= T
    pd.testing.assert_frame_equal(a.loc[keep, ["f_model", "f_bench", "slope"]],
                                  b.loc[keep, ["f_model", "f_bench", "slope"]], rtol=1e-12)
    assert not np.allclose(a.loc[~keep, "f_model"], b.loc[~keep, "f_model"])


def test_panel_forecast_matches_preregistered_formula():
    R, Z = _panel()
    fc = pn.panel_oos(R, Z, "1997-01", "2005-01", "2005-01")
    t = pd.Period("2004-12", "M")
    rows = []
    for i in R.columns:                                           # within-industry pooled OLS by hand
        d = pd.DataFrame({"z": Z[i].loc["1997-01":"2004-11"], "y": R[i].shift(-1).loc["1997-01":"2004-11"]}).dropna()
        rows.append(d - d.mean())
    d = pd.concat(rows)
    b = (d["z"] * d["y"]).sum() / (d["z"] ** 2).sum()
    for i in R.columns:
        h = R[i].loc["1997-02":"2004-12"].mean()
        r = fc[(fc.t == t) & (fc.industry == i)].iloc[0]
        assert r["f_bench"] == pytest.approx(h)
        assert r["f_model"] == pytest.approx(h + b * Z.loc[t, i])
    assert b < 0


def test_pooled_r2_and_clark_west_signs():
    R, Z = _panel()
    fc = pn.panel_oos(R, Z, "1997-01", "2003-01", "2012-12")
    assert pn.pooled_r2_os(fc) > 0
    assert pn.panel_clark_west(fc, 6)["cw_p"] < 0.05
    assert pn.pooled_slope(R, Z, "1997-01", "2012-11")["beta"] < 0


def test_industry_indices_ignore_later_filings():
    f = _filings()
    g = f.copy()
    late = g["ym"] > T
    g.loc[late, "n_neg"] = g.loc[late, "n_neg"] * 3 + 5
    g.loc[late, "is_10k"] = ~g.loc[late, "is_10k"]
    a, b = pn.industry_indices(f, MONTHS, CFG), pn.industry_indices(g, MONTHS, CFG)
    for k in ("level", "z", "z_level"):
        pd.testing.assert_frame_equal(a[k].loc[:str(T)], b[k].loc[:str(T)], check_exact=False, rtol=1e-12)


# ---------------------------------------------------------------- rotation
def test_rotation_weights_past_only_and_legs():
    _, Z = _panel(k=48)
    W, W2 = pn.rotation_weights(Z, 0.2), pn.rotation_weights(_shock(Z), 0.2)
    pd.testing.assert_frame_equal(W.loc[:str(T)], W2.loc[:str(T)])
    t = pd.Period("2005-01", "M")
    assert (W.loc[t] > 0).sum() == round(0.2 * Z.loc[t].notna().sum()) == (W.loc[t] < 0).sum()
    assert W.loc[t][W.loc[t] > 0].sum() == pytest.approx(1) and W.loc[t][W.loc[t] < 0].sum() == pytest.approx(-1)
    lo = Z.loc[t].dropna().sort_values().index[:10]
    assert (W.loc[t, lo] > 0).all()                               # long the LOWEST sentiment


def test_rotation_costs_and_turnover():
    idx = pd.period_range("2004-12", "2005-06", freq="M")
    W = pd.DataFrame({1: 0.5, 2: 0.5, 3: -0.5, 4: -0.5}, index=idx)
    R = pd.DataFrame(0.0, index=pd.period_range("2004-12", "2005-07", freq="M"), columns=[1, 2, 3, 4])
    out = pn.rotation_returns(W, R, "2005-01", "2005-06", cost_bp=10)
    assert out["turnover"].iloc[0] == pytest.approx(2) and (out["turnover"].iloc[1:] == 0).all()
    assert out["net"].iloc[0] == pytest.approx(-0.20)            # 10 bp x 2 units = 20 bp = 0.20 percent


def test_alpha_bootstrap_p():
    rng = np.random.default_rng(0)
    idx = pd.period_range("2005-01", "2025-12", freq="M")
    F = pd.DataFrame(rng.normal(0, 4, (len(idx), 2)), index=idx, columns=["a", "b"])
    good = 1.0 + 0.3 * F["a"] + pd.Series(rng.normal(0, 2, len(idx)), idx)
    assert pn.alpha_test(good, F, ["a", "b"], 6, 500, 6, 1)["p_boot"] < 0.01
    bad = -0.5 + pd.Series(rng.normal(0, 2, len(idx)), idx)
    assert pn.alpha_test(bad, F, ["a", "b"], 6, 500, 6, 1)["p_boot"] > 0.5


# ---------------------------------------------------------------- ML
def test_cv_blocks_are_forward_chaining():
    for n, k in ((60, 4), (72, 5), (150, 5), (340, 5)):         # 60 months: the first 12-month block has no
        sp = ml.cv_blocks(n, 5, 12)                              # training data, so only 4 folds remain
        assert len(sp) == k
        for tr, va in sp:
            assert tr.max() < va.min() and tr.min() == 0 and va.max() < n
        vals = np.concatenate([va for _, va in sp])
        assert len(vals) == len(set(vals))


@pytest.mark.parametrize("model,grid", [
    ("ridge", {"alpha": [0.1, 10.0, 1000.0]}),
    ("rf", {"n_estimators": [30], "max_depth": [2, None], "min_samples_leaf": [10], "max_features": [0.5]}),
    ("gbr", {"learning_rate": [0.1], "n_estimators": [10, 30], "max_depth": [1, 2], "min_samples_leaf": [10],
             "subsample": [0.7]})])
def test_walk_forward_uses_past_data_only(model, grid):
    rng = np.random.default_rng(4)
    idx = pd.period_range("1997-01", "2010-12", freq="M")
    X = pd.DataFrame(rng.normal(size=(len(idx), 3)), index=idx, columns=["s", "a", "b"])
    r = pd.Series(rng.normal(0.5, 4, len(idx)), idx) - 0.8 * X["s"].shift(1).fillna(0)
    c = {"cv_folds": 3, "cv_min_block": 12}
    T2 = pd.Period("2006-06", "M")
    a = ml.walk_forward(r, X, model, grid, "1997-01", "2005-01", "2007-12", c, 0, n_jobs=1)
    Xs, rs = X.copy(), r.copy()
    Xs.loc[Xs.index > T2] = Xs.loc[Xs.index > T2] * -4 + 3
    rs.loc[rs.index > T2] = rs.loc[rs.index > T2] * -4 + 3
    b = ml.walk_forward(rs, Xs, model, grid, "1997-01", "2005-01", "2007-12", c, 0, n_jobs=1)
    k = a["forecasts"].index <= T2
    np.testing.assert_allclose(a["forecasts"].loc[k, ["f_model", "f_bench"]].values,
                               b["forecasts"].loc[k, ["f_model", "f_bench"]].values, rtol=1e-10)
    assert not np.allclose(a["forecasts"].loc[~k, "f_model"], b["forecasts"].loc[~k, "f_model"])
    assert (a["tuning"]["t"].apply(lambda t: (t + 1).month == 1)).iloc[1:].all()   # retuned each January


# ---------------------------------------------------------------- MD&A sample and parsing
def test_sample_quota_determinism_and_replacement():
    f = _filings()
    elig = pd.Series(np.random.default_rng(1).random(len(f)) < 0.7, index=f.index)   # 30% lack a usable MD&A
    a, b = lt.draw_sample(f, CFG, 42, elig), lt.draw_sample(f, CFG, 42, elig)
    pd.testing.assert_frame_equal(a, b)
    q = a.groupby(["ym", "is_10k"])["quota"].first().groupby("ym").sum()
    assert (q == 30).all()
    assert (a.groupby("ym")["chosen"].sum() == 30).all()
    assert a.loc[a["chosen"], "eligible"].all()
    for _, g in a.groupby(["ym", "is_10k"]):                      # chosen = first eligible candidates in rank order
        g = g.sort_values("rank")
        last = g.loc[g["chosen"], "rank"].max()
        assert g.loc[(g["rank"] <= last) & g["eligible"], "chosen"].all()
    assert not a["ffind"].isin(CFG["data"]["exclude_ffind_market"]).any()


def test_archive_of():
    assert [lt.archive_of(pd.Timestamp(d)) for d in ("1997-03-01", "2001-01-02", "2005-12-31", "2006-01-01",
                                                     "2020-12-31", "2023-05-05")] == \
        ["1993-2000", "2001-2005", "2001-2005", "2006-2010", "2016-2020", "2023"]


def test_sentences_and_dictionary_tone():
    D = {"words": frozenset({"THE", "RESULTS", "IMPROVED", "LOSS", "WE", "OPERATIONS"}),
         "pos_cur": frozenset({"IMPROVED"}), "neg_cur": frozenset({"LOSS"}), "pos_11": frozenset(),
         "neg_11": frozenset()}
    s = " ".join(["We improved the results of operations."] * 40) + " Loss."
    assert len(lt.sentences(s)) == 40
    assert lt.dictionary_tone(s, D)["lm_tone"] > 0


def test_phase2_runner_smoke_synthetic():
    """End to end on synthetic data with tiny grids (no real data, no real out-of-sample result)."""
    from mgrsent import phase2
    rng = np.random.default_rng(9)
    mon = pd.period_range("1994-01", "2011-12", freq="M")
    n = 60000
    days = rng.integers(0, (mon[-2].end_time - mon[0].start_time).days, n)
    date = mon[0].start_time + pd.to_timedelta(days, "D")
    nw = rng.integers(2000, 50000, n)
    k = rng.random(n) < 0.25
    fl = pd.DataFrame({"acc": [f"{i:010d}-00-000000" for i in range(n)], "cik": rng.integers(1, 3000, n),
                       "date": date, "ym": date.to_period("M"), "ffind": rng.integers(1, 49, n), "n_words": nw,
                       "n_pos": rng.binomial(nw, 0.006), "n_neg": rng.binomial(nw, 0.016),
                       "form": np.where(k, "10-K", "10-Q"), "is_10k": k})
    ff48 = pd.DataFrame(rng.normal(1, 5, (len(mon), 48)), index=mon, columns=range(1, 49))
    fac = pd.DataFrame(rng.normal(0.5, 3, (len(mon), 7)), index=mon,
                       columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "RF"])
    fac["RF"] = 0.2
    gw = pd.DataFrame(rng.normal(size=(len(mon), 14)), index=mon, columns=phase2.GW)
    cfg = {**CFG, "seed": 1,
           "data": {"exclude_ffind_market": [31, 44, 45, 46, 47], "last_filing_month": "2011-10"},
           "extension": {"index_start": "1997-01", "oos_start": "2005-01", "oos_end": "2011-11",
                         "rotation_quantile": 0.2, "factor_model": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"],
                         "factor_model_robust": ["Mkt-RF", "SMB", "HML", "Mom"]},
           "success_criteria": {"nw_lags": 6, "alpha_primary": 0.05, "alpha_economic": 0.05, "bootstrap_ci_level": 0.9},
           "timing": {"gamma": 5, "w_min": 0, "w_max": 1.5, "var_window": 60},
           "costs": {"main_bp": 10, "robustness_bp": [0, 25]}, "bootstrap": {"reps": 30, "mean_block": 6},
           "ml": {"features": ["sentiment"] + phase2.GW, "cv_folds": 3, "cv_min_block": 12, "models": ["ridge", "rf"],
                  "grids": {"ridge": {"alpha": [1.0, 100.0]},
                            "rf": {"n_estimators": [20], "max_depth": [2], "min_samples_leaf": [10],
                                   "max_features": [0.5]}}}}
    out = phase2.evaluate(fl, ff48, fac, cfg)
    ca, cb = phase2.criteria(out, cfg)
    assert {"met", "r2os", "cw_p"} <= set(ca) and {"met", "alpha_p_boot"} <= set(cb)
    assert out["panel"]["n"].iloc[0] > 40 * 70 and len(out["rotation"]) == 6
    m = phase2.run_ml(out["market_index"]["z"], gw, fac["Mkt-RF"], cfg, n_jobs=1)
    assert len(m["table"]) == 3 and m["shap"]["rf"] is not None and m["shap"]["ridge"] is None
    from mgrsent import phase3
    tt = phase3.timing_table({"x": out["market_fc_detrended"]}, fac["Mkt-RF"], fac["RF"], cfg)
    assert len(tt) == 3 and (tt["cer_lo"] <= tt["cer_hi"]).all()
    rec = pd.Series((np.arange(len(mon)) % 40 < 6).astype(int), index=mon)
    c2 = {**cfg, "extension": {**cfg["extension"], "subperiods": [["2005-01", "2007-12"], ["2008-01", "2011-11"]]}}
    sp = phase3.subperiods(out["market_fc_detrended"], out["panel_fc_detrended"],
                           out["rotation_returns"][("detrended", 10)], fac, fac["Mkt-RF"], fac["RF"], c2)
    assert list(sp["period"]) == ["full", "before 2008", "2008 to 2014"]
    assert len(phase3.regimes(out["market_fc_detrended"], out["panel_fc_detrended"],
                              out["rotation_returns"][("detrended", 10)], rec)) == 2
