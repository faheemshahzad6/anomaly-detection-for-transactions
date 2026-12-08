"""Stage 3: the supervised model. LightGBM on the labelled training period, stopped early on validation."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from anomaly_detection_for_transactions import models
from anomaly_detection_for_transactions.data import FEATURES
from anomaly_detection_for_transactions.run import ROOT, SMOKE, THREADS, WORK, environment, write_json


def main() -> None:
    train = pd.read_pickle(WORK / "train.pkl")
    valid = pd.read_pickle(WORK / "valid.pkl")
    test = pd.read_pickle(WORK / "test.pkl")
    t0 = time.time()
    booster, curve = models.fit_lgbm(train[FEATURES], train["Class"].to_numpy(), valid[FEATURES],
                                     valid["Class"].to_numpy(), THREADS)
    seconds = round(time.time() - t0, 1)
    np.savez(WORK / "scores_lgbm.npz", valid=models.lgbm_score(booster, valid[FEATURES]),
             test=models.lgbm_score(booster, test[FEATURES]))
    model_dir = WORK if SMOKE else ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    booster.save_model(str(model_dir / "lgbm.txt"), num_iteration=booster.best_iteration)
    write_json("train.json", {
        "params": models.LGBM_PARAMS,
        "best_iteration": int(booster.best_iteration),
        "rounds_run": len(curve),
        "valid_ap_at_best": float(curve[booster.best_iteration - 1]),
        "valid_ap_first_round": float(curve[0]),
        "train_transactions": len(train),
        "train_frauds": int(train["Class"].sum()),
        "seconds": seconds,
        "environment": environment(),
    })
    print("best iteration", booster.best_iteration, "valid AP", curve[booster.best_iteration - 1])


if __name__ == "__main__":
    main()
