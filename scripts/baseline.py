"""Stage 2: the baselines that need no labels. An amount rule, an isolation forest and ECOD.

The unsupervised models are fitted on the training period without its labels.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from anomaly_detection_for_transactions import models
from anomaly_detection_for_transactions.data import FEATURES, PCA_COLUMNS
from anomaly_detection_for_transactions.run import THREADS, WORK, environment, write_json


def main() -> None:
    train = pd.read_pickle(WORK / "train.pkl")
    valid = pd.read_pickle(WORK / "valid.pkl")
    test = pd.read_pickle(WORK / "test.pkl")
    timings = {}

    np.savez(WORK / "scores_amount.npz", valid=models.amount_score(valid), test=models.amount_score(test))

    t0 = time.time()
    forest = models.fit_isolation_forest(train[FEATURES], THREADS)
    np.savez(WORK / "scores_iforest.npz", valid=models.isolation_forest_score(forest, valid[FEATURES]),
             test=models.isolation_forest_score(forest, test[FEATURES]))
    timings["isolation_forest_fit_and_score_s"] = round(time.time() - t0, 1)

    # Variation added after the test result: the same forest on the 28 components only.
    forest_pca = models.fit_isolation_forest(train[PCA_COLUMNS], THREADS)
    np.savez(WORK / "scores_iforest_pca.npz", valid=models.isolation_forest_score(forest_pca, valid[PCA_COLUMNS]),
             test=models.isolation_forest_score(forest_pca, test[PCA_COLUMNS]))

    t0 = time.time()
    ecod = models.fit_ecod(train[FEATURES], THREADS)
    np.savez(WORK / "scores_ecod.npz", valid=models.ecod_score(ecod, valid[FEATURES]),
             test=models.ecod_score(ecod, test[FEATURES]))
    timings["ecod_fit_and_score_s"] = round(time.time() - t0, 1)

    write_json("unsupervised.json", {
        "isolation_forest": {"n_estimators": 300, "max_samples": 256, "seed": models.SEED},
        "ecod": {"note": "parameter-free; empirical tail probabilities per feature"},
        "fitted_on": "training period, labels not used",
        "features": FEATURES,
        "timings": timings,
        "environment": environment(),
    })
    print(timings)


if __name__ == "__main__":
    main()
