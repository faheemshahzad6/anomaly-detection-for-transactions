"""Turn the features that raised a score into short sentences a reviewer can check."""

from __future__ import annotations

import numpy as np
import pandas as pd


def describe_position(value: float, reference: np.ndarray) -> str:
    """Where a value sits among the reference values, in words."""
    ref = np.asarray(reference, dtype=float)
    below = float(np.mean(ref < value))
    if below >= 0.5:
        return f"higher than {pct(below)} of normal transactions"
    return f"lower than {pct(1 - below)} of normal transactions"


def pct(x: float) -> str:
    if x >= 0.999:
        return "99.9%"
    if x >= 0.99:
        return f"{100 * x:.1f}%"
    return f"{100 * x:.0f}%"


def sentence(feature: str, value: float, reference: np.ndarray) -> str:
    position = describe_position(value, reference)
    if feature == "Amount":
        return f"The amount, {value:,.2f}, is {position}."
    if feature == "hour":
        share = float(np.mean(np.asarray(reference) == int(value)))
        quiet = "a quiet hour: only " if share < 1 / 24 else ""
        return (f"It happened in hour {int(value)} of the dataset's clock, {quiet}{100 * share:.1f}% of normal "
                "transactions fall in that hour (the clock starts at the first transaction, not at midnight).")
    lo, hi = np.percentile(reference, [5, 95])
    return (f"Hidden component {feature} is {value:.2f}, {position} "
            f"(the middle 90% of normal ones lie between {lo:.2f} and {hi:.2f}).")


def reasons_for(row: pd.Series, contributions: np.ndarray, features: list[str],
                normal_reference: pd.DataFrame, top: int = 3) -> list[dict]:
    """The top features that pushed this transaction's score up, each with its sentence."""
    contrib = np.asarray(contributions[: len(features)], dtype=float)
    order = [i for i in np.argsort(-contrib) if contrib[i] > 0][:top]
    out = []
    for i in order:
        f = features[i]
        out.append({
            "feature": f,
            "value": float(row[f]),
            "contribution_log_odds": round(float(contrib[i]), 3),
            "sentence": sentence(f, float(row[f]), normal_reference[f].to_numpy()),
        })
    return out
