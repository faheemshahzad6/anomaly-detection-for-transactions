"""Stage 1: read the raw file, add the hour feature, split by time and save the three periods."""

from __future__ import annotations

import hashlib
import time

import numpy as np

from anomaly_detection_for_transactions.data import (
    TRAIN_END_H,
    VALID_END_H,
    add_features,
    load_arff,
    time_split,
)
from anomaly_detection_for_transactions.run import RAW, SMOKE, WORK, environment, setup, write_json


def summary(df) -> dict:
    return {
        "transactions": len(df),
        "frauds": int(df["Class"].sum()),
        "fraud_rate": float(df["Class"].mean()),
        "hours": [round(float(df["Time"].min()) / 3600, 2), round(float(df["Time"].max()) / 3600, 2)],
    }


def main() -> None:
    setup()
    t0 = time.time()
    df = add_features(load_arff(RAW))
    if SMOKE:
        # Tiny slice for a pipeline check: every fraud plus 5% of normal rows.
        rng = np.random.default_rng(0)
        keep = (df["Class"] == 1) | (rng.random(len(df)) < 0.05)
        df = df[keep]
    split = time_split(df)
    for name in ("train", "valid", "test"):
        getattr(split, name).to_pickle(WORK / f"{name}.pkl")
    write_json("data.json", {
        "dataset": "OpenML 1597 (creditcard), 284,807 card transactions over two days in September 2013",
        "file_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
        "split_hours": {"train_end": TRAIN_END_H, "valid_end": VALID_END_H},
        "all": summary(df),
        "train": summary(split.train),
        "valid": summary(split.valid),
        "test": summary(split.test),
        "seconds": round(time.time() - t0, 1),
        "environment": environment(),
    })
    print({k: summary(getattr(split, k)) for k in ("train", "valid", "test")})


if __name__ == "__main__":
    main()
