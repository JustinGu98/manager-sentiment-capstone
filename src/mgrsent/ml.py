"""Phase 2: ML forecast combinations of manager sentiment and the Goyal-Welch predictors (market level).

Walk-forward: a forecast formed at the end of month t is fitted on pairs (x_s, r_{s+1}) with s+1 <= t. Features
are standardised with the training mean and sd. Hyperparameters are re-tuned every `retune_every_months` (each
January target month) by forward-chaining CV inside the training window only: the last `cv_folds` blocks of
max(cv_min_block, 10% of the training pairs) are each predicted by a model fitted on all earlier pairs; loss MSE.
Models are refitted every month with the current hyperparameters. Benchmark: the historical mean of the same
training returns. Boundary selections (a tuned value at the edge of its grid) are logged per retune.
"""
from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge

log = logging.getLogger(__name__)


def expand_grid(spec: dict) -> dict[str, list]:
    out = {}
    for k, v in spec.items():
        if isinstance(v, dict) and "logspace" in v:
            a, b, n = v["logspace"]
            out[k] = list(np.logspace(a, b, int(n)))
        else:
            out[k] = list(v)
    return out


def make(model: str, params: dict, seed: int):
    if model == "ols":
        return LinearRegression()
    if model == "ridge":
        return Ridge(alpha=params["alpha"])
    if model == "enet":
        return ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=50000, tol=1e-6)
    if model == "rf":
        return RandomForestRegressor(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                                     min_samples_leaf=params["min_samples_leaf"], max_features=params["max_features"],
                                     random_state=seed, n_jobs=1)
    if model == "gbr":
        return GradientBoostingRegressor(learning_rate=params["learning_rate"], n_estimators=params["n_estimators"],
                                         max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
                                         subsample=params["subsample"], random_state=seed)
    raise ValueError(model)


def cv_blocks(n: int, folds: int, min_block: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-chaining splits of 0..n-1: the last `folds` blocks of size max(min_block, n // 10); each block is
    validated by a model fitted on all earlier observations."""
    size = max(min_block, n // 10)
    out = []
    for k in range(folds, 0, -1):
        lo = n - k * size
        if lo < max(min_block, 2):
            continue
        out.append((np.arange(lo), np.arange(lo, min(lo + size, n))))
    return out


def _standardise(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m, s = Xtr.mean(0), Xtr.std(0, ddof=1)
    s[~np.isfinite(s) | (s == 0)] = 1.0
    return (Xtr - m) / s, (Xte - m) / s


def _cv_loss(model, params, X, y, splits, seed):
    """Mean validation MSE over forward-chaining splits. For gbr, all n_estimators values come from one fit."""
    if model == "gbr":
        ns = params["_n_list"]
        p = {**params, "n_estimators": max(ns)}
        loss = np.zeros(len(ns))
        for tr, va in splits:
            Xa, Xb = _standardise(X[tr], X[va])
            m = make("gbr", p, seed).fit(Xa, y[tr])
            stages = {i + 1: f for i, f in enumerate(m.staged_predict(Xb))}
            loss += np.array([np.mean((y[va] - stages[n]) ** 2) for n in ns])
        return list(loss / len(splits))
    loss = 0.0
    for tr, va in splits:
        Xa, Xb = _standardise(X[tr], X[va])
        loss += np.mean((y[va] - make(model, params, seed).fit(Xa, y[tr]).predict(Xb)) ** 2)
    return loss / len(splits)


def tune(model: str, grid: dict, X: np.ndarray, y: np.ndarray, folds: int, min_block: int, seed: int,
         n_jobs: int = -1) -> tuple[dict, list[str]]:
    """Best hyperparameters by forward-chaining CV; also the names of parameters selected at a grid edge."""
    if model == "ols":
        return {}, []
    splits = cv_blocks(len(y), folds, min_block)
    keys = [k for k in grid if not (model == "gbr" and k == "n_estimators")]
    combos = [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])]
    if model == "gbr":
        for c in combos:
            c["_n_list"] = grid["n_estimators"]
    losses = Parallel(n_jobs=n_jobs)(delayed(_cv_loss)(model, c, X, y, splits, seed) for c in combos)
    if model == "gbr":
        cand = [({**{k: v for k, v in c.items() if k != "_n_list"}, "n_estimators": n}, l)
                for c, ls in zip(combos, losses) for n, l in zip(grid["n_estimators"], ls)]
    else:
        cand = list(zip(combos, losses))
    best = min(cand, key=lambda z: z[1])[0]
    edge = [k for k, v in grid.items() if len(v) > 1 and (best[k] == v[0] or best[k] == v[-1])]
    return best, edge


def walk_forward(r: pd.Series, X: pd.DataFrame, model: str, grid: dict, train_start: str, first_target: str,
                 last_target: str, cfg_ml: dict, seed: int, shap_values: bool = False, n_jobs: int = -1) -> dict:
    """Monthly walk-forward forecasts of r_{t+1}. r: excess return (percent) indexed by return month; X: features
    indexed by formation month. Returns forecasts (y, f_model, f_bench by formation t), the tuning log and,
    for tree models with shap_values, the SHAP values of each month's forecast."""
    rn = r.shift(-1)
    t0, t1 = pd.Period(first_target, "M") - 1, pd.Period(last_target, "M") - 1
    rows, tlog, shap_rows = [], [], []
    params = None
    for t in pd.period_range(t0, t1, freq="M"):
        tr = pd.concat([X, rn.rename("y")], axis=1).loc[train_start:str(t - 1)].dropna()
        xt = X.loc[[t]] if t in X.index else None
        if xt is None or xt.isna().any().any() or t + 1 not in r.index or len(tr) < 24:
            continue
        Xtr, ytr = tr[X.columns].values, tr["y"].values
        if params is None or (t + 1).month == 1:
            params, edge = tune(model, grid, Xtr, ytr, cfg_ml["cv_folds"], cfg_ml["cv_min_block"], seed, n_jobs)
            tlog.append({"t": t, "n_train": len(ytr), "n_folds": len(cv_blocks(len(ytr), cfg_ml["cv_folds"],
                                                                         cfg_ml["cv_min_block"])),
                         **{k: v for k, v in params.items()}, "edge": ",".join(edge)})
        Xa, Xb = _standardise(Xtr, xt.values)
        m = make(model, {**params} if params else {}, seed).fit(Xa, ytr)
        rows.append((t, r.loc[t + 1], float(m.predict(Xb)[0]), float(ytr.mean())))
        if shap_values and model in ("rf", "gbr"):
            import shap
            sv = shap.TreeExplainer(m).shap_values(Xb)
            shap_rows.append(pd.Series(np.ravel(sv), index=X.columns, name=t))
    fc = pd.DataFrame(rows, columns=["t", "y", "f_model", "f_bench"]).set_index("t")
    fc.index = pd.PeriodIndex(fc.index, freq="M")
    return {"forecasts": fc, "tuning": pd.DataFrame(tlog),
            "shap": pd.DataFrame(shap_rows) if shap_rows else None}
