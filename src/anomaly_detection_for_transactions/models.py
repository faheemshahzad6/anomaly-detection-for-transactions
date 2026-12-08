"""The scorers: isolation forest, ECOD, gradient boosting and a simple amount rule."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from pyod.models.ecod import ECOD
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

SEED = 7


def fit_isolation_forest(x: pd.DataFrame, n_jobs: int) -> IsolationForest:
    model = IsolationForest(n_estimators=300, max_samples=256, random_state=SEED, n_jobs=n_jobs)
    return model.fit(x.to_numpy())


def isolation_forest_score(model: IsolationForest, x: pd.DataFrame) -> np.ndarray:
    # score_samples is higher for normal points; flip it so higher means more unusual.
    return -model.score_samples(x.to_numpy())


def fit_ecod(x: pd.DataFrame, n_jobs: int) -> ECOD:
    model = ECOD(n_jobs=n_jobs)
    model.fit(x.to_numpy())
    return model


def ecod_score(model: ECOD, x: pd.DataFrame) -> np.ndarray:
    return model.decision_function(x.to_numpy())


LGBM_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": SEED,
    "deterministic": True,
    "verbose": -1,
}


def fit_lgbm(x_train: pd.DataFrame, y_train: np.ndarray, x_valid: pd.DataFrame, y_valid: np.ndarray,
             n_jobs: int, max_rounds: int = 2000, patience: int = 100) -> tuple[lgb.Booster, list[float]]:
    """Train with early stopping on validation average precision; returns the model and the AP curve."""
    params = {**LGBM_PARAMS, "num_threads": n_jobs}
    dtrain = lgb.Dataset(x_train, label=y_train)
    dvalid = lgb.Dataset(x_valid, label=y_valid, reference=dtrain)
    curve: list[float] = []

    def ap_metric(preds, data):
        ap = average_precision_score(data.get_label(), preds)
        return "ap", ap, True

    booster = lgb.train(
        params, dtrain, num_boost_round=max_rounds, valid_sets=[dvalid], feval=ap_metric,
        callbacks=[lgb.early_stopping(patience, verbose=False), lgb.record_evaluation(rec := {})],
    )
    curve = list(rec["valid_0"]["ap"])
    return booster, curve


def lgbm_score(booster: lgb.Booster, x: pd.DataFrame) -> np.ndarray:
    return booster.predict(x, num_iteration=booster.best_iteration)


def lgbm_contributions(booster: lgb.Booster, x: pd.DataFrame) -> np.ndarray:
    """Per-feature contributions in log-odds (TreeSHAP); the last column is the base value."""
    return booster.predict(x, num_iteration=booster.best_iteration, pred_contrib=True)


def amount_score(x: pd.DataFrame) -> np.ndarray:
    return x["Amount"].to_numpy(dtype=float)
