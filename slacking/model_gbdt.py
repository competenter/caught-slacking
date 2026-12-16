"""LightGBM per-step classifier with participant-grouped out-of-fold prediction.

The objective is cross-entropy on the soft label (fraction of the step that is unfocused), weighted
by the seconds the step represents, so the loss is a time-weighted likelihood like the metric.
"""

from __future__ import annotations

import os
from copy import deepcopy

import lightgbm as lgb
import numpy as np

DEFAULT_PARAMS = {
    "objective": "cross_entropy",
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 0,
    "num_threads": os.cpu_count() or 8,
}


def fit(X, y, w, params: dict | None = None, rounds: int = 400, valid=None):
    """Train one booster; `valid` = (X, y, w) records a validation curve (no early stopping)."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    train = lgb.Dataset(X, label=y, weight=w, free_raw_data=False)
    curve: dict = {}
    callbacks = [lgb.record_evaluation(curve)]
    valid_sets = []
    if valid is not None:
        valid_sets = [lgb.Dataset(valid[0], label=valid[1], weight=valid[2], reference=train)]
        p = {**p, "metric": "cross_entropy"}
    booster = lgb.train(p, train, num_boost_round=rounds, valid_sets=valid_sets, callbacks=callbacks)
    return booster, curve


def cv_oof(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, row_fold: np.ndarray, params: dict | None = None,
    rounds: int = 400, predict_rows: np.ndarray | None = None, log=print,
):
    """Train one model per fold on the other folds (lockbox rows, fold -1, are never trained on).

    Returns (oof, boosters, curves, extra): oof[i] is the prediction of the model that never saw row
    i's participant; extra is an array [n_folds, len(predict_rows)] with each fold model's prediction
    on `predict_rows` (e.g. the lockbox), or None.
    """
    folds = sorted(set(row_fold.tolist()) - {-1})
    oof = np.full(len(y), np.nan, np.float32)
    extra = None if predict_rows is None else []
    boosters, curves = [], []
    for k in folds:
        tr = np.flatnonzero((row_fold != k) & (row_fold != -1))
        te = np.flatnonzero(row_fold == k)
        booster, curve = fit(X[tr], y[tr], w[tr], params, rounds, valid=(X[te], y[te], w[te]))
        oof[te] = booster.predict(X[te])
        if extra is not None:
            extra.append(booster.predict(X[predict_rows]))
        boosters.append(booster)
        curves.append(curve["valid_0"]["cross_entropy"])
        log(f"fold {k}: train rows {len(tr)}, held-out rows {len(te)}, "
            f"valid xent {curves[-1][-1]:.5f} (best {min(curves[-1]):.5f} @ {int(np.argmin(curves[-1])) + 1})")
    return oof, boosters, curves, (None if extra is None else np.stack(extra))


def importance_table(boosters: list, names: list[str]) -> list[tuple[str, float]]:
    """Mean gain importance across boosters, descending."""
    gain = np.mean([b.feature_importance("gain") for b in boosters], axis=0)
    order = np.argsort(-gain)
    total = gain.sum() or 1.0
    return [(names[i], float(gain[i] / total)) for i in order]


def with_overrides(params: dict | None, **kw) -> dict:
    out = deepcopy(params or {})
    out.update(kw)
    return out
