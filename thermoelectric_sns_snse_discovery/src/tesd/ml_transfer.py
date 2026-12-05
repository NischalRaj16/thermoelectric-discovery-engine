"""Gradient-boosted transfer learning with grouped out-of-fold validation (spec 7.2).

Targets (internal):
    log10 sigma [S/m], S [uV/K] (signed), log10 kappa [W/(m K)]
zT is derived from the three predictions.

Strategies
    dummy_mean    baseline: mean of the target-family training rows
    ridge_target  baseline: standardised ridge regression on target-family rows
    source_only   XGBoost on source rows only (no SnS/SnSe at all)
    target_only   XGBoost on target-family training rows only
    xgb_warmstart XGBoost stage 1 on source, stage 2 continues boosting on target
                  (kept as a reported negative result: the source prior for S has the
                  wrong sign on many SnSe rows and shallow stage-2 trees cannot undo it)
    xgb_transfer  XGBoost stage 1 on source; stage 2 is an XGBoost on target rows
                  that takes the stage-1 prediction as an extra input feature
    cat_weighted  CatBoost on source + target with target sample weight

SEED = 0 is arbitrary and carries no meaning; it only makes runs repeatable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import physics

SEED = 0
TARGETS = ("log_sigma", "S_uV", "log_kappa")


def make_targets(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "log_sigma": np.log10(df["sigma_S_m"].astype(float)),
        "S_uV": df["S_V_K"].astype(float) * 1e6,
        "log_kappa": np.log10(df["kappa_W_mK"].astype(float)),
        "zT": physics.zT(df["S_V_K"].astype(float), df["sigma_S_m"].astype(float),
                         df["kappa_W_mK"].astype(float), df["T_K"].astype(float)),
    }, index=df.index)


def derived_zT(pred: pd.DataFrame, T) -> np.ndarray:
    return physics.zT(pred["S_uV"].values * 1e-6, 10 ** pred["log_sigma"].values,
                      10 ** pred["log_kappa"].values, np.asarray(T, dtype=float))


@dataclass
class MLConfig:
    """HEURISTIC hyperparameters, fixed before evaluation (not tuned on test folds)."""
    xgb_stage1: dict = field(default_factory=lambda: dict(
        n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0))
    xgb_stage2_trees: int = 300
    xgb_stage2_lr: float = 0.03
    xgb_stage2_depth: int = 3
    cat: dict = field(default_factory=lambda: dict(
        iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=3.0))
    target_weight: float = 5.0
    ridge_alpha: float = 10.0
    n_splits: int = 5
    fast: bool = False  # tests only: shrink everything

    def scaled(self) -> "MLConfig":
        if not self.fast:
            return self
        c = MLConfig(**{**self.__dict__})
        c.xgb_stage1 = {**self.xgb_stage1, "n_estimators": 30}
        c.xgb_stage2_trees = 15
        c.cat = {**self.cat, "iterations": 30}
        return c


def _xgb(params):
    import xgboost as xgb
    return xgb.XGBRegressor(**params, random_state=SEED, n_jobs=-1, tree_method="hist")


def fit_xgb_warmstart(Xs, ys, Xt, yt, cfg: MLConfig):
    """Stage 1 on source rows, stage 2 adds shallow trees fitted on target rows."""
    m1 = _xgb(cfg.xgb_stage1)
    m1.fit(Xs, ys)
    if len(Xt) == 0:
        return m1
    p2 = {**cfg.xgb_stage1, "n_estimators": cfg.xgb_stage2_trees,
          "learning_rate": cfg.xgb_stage2_lr, "max_depth": cfg.xgb_stage2_depth}
    m2 = _xgb(p2)
    m2.fit(Xt, yt, xgb_model=m1.get_booster())
    return m2


class StackedTransfer:
    """Stage-1 source model whose prediction is fed as a feature to a stage-2 target model."""

    def __init__(self, m1, m2):
        self.m1, self.m2 = m1, m2

    def _aug(self, X):
        A = X.copy()
        A["source_pred"] = self.m1.predict(X)
        return A

    def predict(self, X):
        return self.m2.predict(self._aug(X))


def fit_xgb_transfer(Xs, ys, Xt, yt, cfg: MLConfig):
    """Feature-based transfer. The source model never sees target rows, so its
    prediction on target training rows is not leaked from their labels."""
    m1 = _xgb(cfg.xgb_stage1)
    m1.fit(Xs, ys)
    if len(Xt) == 0:
        return m1
    p2 = {**cfg.xgb_stage1, "n_estimators": cfg.xgb_stage2_trees, "max_depth": cfg.xgb_stage2_depth}
    st = StackedTransfer(m1, _xgb(p2))
    st.m2.fit(st._aug(Xt), yt)
    return st


def fit_xgb_plain(X, y, cfg: MLConfig):
    m = _xgb(cfg.xgb_stage1)
    m.fit(X, y)
    return m


def fit_cat_weighted(Xs, ys, Xt, yt, cfg: MLConfig):
    from catboost import CatBoostRegressor
    X = pd.concat([Xs, Xt])
    y = np.concatenate([ys, yt])
    w = np.concatenate([np.ones(len(Xs)), np.full(len(Xt), cfg.target_weight)])
    m = CatBoostRegressor(**cfg.cat, random_seed=SEED, verbose=False, allow_writing_files=False,
                          thread_count=-1)
    m.fit(X, y, sample_weight=w)
    return m


def fit_dummy(Xs, ys, Xt, yt, cfg):
    return DummyRegressor(strategy="mean").fit(Xt, yt)


def fit_ridge(Xs, ys, Xt, yt, cfg):
    return make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=cfg.ridge_alpha)).fit(Xt, yt)


STRATEGIES = {
    "dummy_mean": fit_dummy,
    "ridge_target": fit_ridge,
    "source_only": lambda Xs, ys, Xt, yt, c: fit_xgb_plain(Xs, ys, c),
    "target_only": lambda Xs, ys, Xt, yt, c: fit_xgb_plain(Xt, yt, c),
    "xgb_warmstart": fit_xgb_warmstart,
    "xgb_transfer": fit_xgb_transfer,
    "cat_weighted": fit_cat_weighted,
}
DEPLOY = ("xgb_transfer", "cat_weighted")


def metrics_block(y_true: pd.DataFrame, y_pred: pd.DataFrame, T, window=(300.0, 600.0)) -> Dict[str, dict]:
    out = {}
    for t in TARGETS:
        out[t] = {"MAE": float(mean_absolute_error(y_true[t], y_pred[t])),
                  "R2": float(r2_score(y_true[t], y_pred[t])), "n": int(len(y_true))}
    zt_p = derived_zT(y_pred, T)
    zt_t = y_true["zT"].values
    T = np.asarray(T, float)
    out["zT_derived"] = {"MAE": float(mean_absolute_error(zt_t, zt_p)), "R2": float(r2_score(zt_t, zt_p))}
    w = (T >= window[0]) & (T <= window[1])
    if w.sum() > 1:
        out["zT_derived_300_600K"] = {"MAE": float(mean_absolute_error(zt_t[w], zt_p[w])),
                                      "R2": float(r2_score(zt_t[w], zt_p[w])), "n": int(w.sum())}
    s_true = 10 ** y_true["log_sigma"] / 100
    s_pred = 10 ** y_pred["log_sigma"] / 100
    out["sigma_S_cm"] = {"MAE": float(mean_absolute_error(s_true, s_pred)),
                         "median_pred_over_true": float(np.median(s_pred / s_true))}
    return out


def grouped_oof(Xs: pd.DataFrame, Ys: pd.DataFrame, Xt: pd.DataFrame, Yt: pd.DataFrame,
                groups: pd.Series, cfg: MLConfig = MLConfig(), strategies: Optional[List[str]] = None,
                log=print) -> dict:
    """GroupKFold over target-family training compositions. Held-out compositions are
    absent from every stage of every strategy. Source rows are always training rows."""
    cfg = cfg.scaled()
    strategies = strategies or list(STRATEGIES)
    g = groups.values
    n_groups = len(np.unique(g))
    k = min(cfg.n_splits, n_groups)
    if k < 2:
        raise ValueError(f"only {n_groups} target composition group(s); cannot cross-validate")
    oof = {s: pd.DataFrame(index=Xt.index, columns=TARGETS, dtype=float) for s in strategies}
    fold_scores = {s: [] for s in strategies}
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=k).split(Xt, groups=g)):
        tr_i, te_i = Xt.index[tr], Xt.index[te]
        for s in strategies:
            for t in TARGETS:
                model = STRATEGIES[s](Xs, Ys[t].values, Xt.loc[tr_i], Yt.loc[tr_i, t].values, cfg)
                oof[s].loc[te_i, t] = model.predict(Xt.loc[te_i])
            zp = derived_zT(oof[s].loc[te_i], Xt.loc[te_i, "T_K"])
            fold_scores[s].append(float(mean_absolute_error(Yt.loc[te_i, "zT"], zp)))
        log(f"  fold {fold + 1}/{k}: held-out compositions={len(np.unique(g[te]))}, rows={len(te)}")
    res = {"n_target_rows": int(len(Xt)), "n_target_groups": int(n_groups),
           "n_source_rows": int(len(Xs)), "k_folds": k, "metrics": {}, "zT_MAE_per_fold": fold_scores}
    for s in strategies:
        res["metrics"][s] = metrics_block(Yt, oof[s], Xt["T_K"].values)
    res["oof"] = oof
    return res


@dataclass
class MLEnsemble:
    feature_names: List[str]
    models: Dict[str, Dict[str, object]]   # strategy -> target -> model
    meta: dict

    def predict(self, X: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        X = X[self.feature_names]
        return {s: pd.DataFrame({t: per_t[t].predict(X) for t in TARGETS}, index=X.index)
                for s, per_t in self.models.items()}

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "MLEnsemble":
        # pickle-based: only load artefacts this project trained itself
        return joblib.load(path)


def fit_final(Xs, Ys, Xt, Yt, cfg: MLConfig = MLConfig(), strategies=DEPLOY, meta=None) -> MLEnsemble:
    cfg = cfg.scaled()
    models = {s: {t: STRATEGIES[s](Xs, Ys[t].values, Xt, Yt[t].values, cfg) for t in TARGETS}
              for s in strategies}
    return MLEnsemble(list(Xs.columns), models, meta or {})


def write_metrics(res: dict, path):
    slim = {k: v for k, v in res.items() if k != "oof"}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(slim, indent=2))
