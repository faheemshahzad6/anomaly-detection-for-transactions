"""Load the card transactions and split them by time."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
COLUMNS = ["Time", *PCA_COLUMNS, "Amount", "Class"]
FEATURES = [*PCA_COLUMNS, "Amount", "hour"]

# Split boundaries in hours since the first transaction, fixed before any model was trained.
TRAIN_END_H = 26.0
VALID_END_H = 36.0


def load_arff(path: Path) -> pd.DataFrame:
    """Read the OpenML ARFF file: header lines start with @, data rows are plain CSV."""
    with open(path) as f:
        skip = 0
        for line in f:
            skip += 1
            if line.strip().lower() == "@data":
                break
    df = pd.read_csv(path, skiprows=skip, header=None, names=COLUMNS, quotechar="'")
    df["Class"] = df["Class"].astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # The clock starts at the first transaction, so this hour is relative, not local time.
    out["hour"] = (out["Time"] // 3600 % 24).astype(int)
    return out


@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, train_end_h: float = TRAIN_END_H, valid_end_h: float = VALID_END_H) -> Split:
    """Everything before train_end_h trains, the next block validates, the rest is the test period."""
    if not 0 < train_end_h < valid_end_h:
        raise ValueError("boundaries must satisfy 0 < train_end < valid_end")
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    hours = df["Time"].to_numpy() / 3600.0
    train = df[hours < train_end_h]
    valid = df[(hours >= train_end_h) & (hours < valid_end_h)]
    test = df[hours >= valid_end_h]
    return Split(train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True))


def shift_ids(time_s: np.ndarray, shift_hours: float) -> np.ndarray:
    """Number each transaction's review shift: fixed blocks of shift_hours since the first transaction."""
    return np.floor(np.asarray(time_s, dtype=float) / (shift_hours * 3600.0)).astype(int)
