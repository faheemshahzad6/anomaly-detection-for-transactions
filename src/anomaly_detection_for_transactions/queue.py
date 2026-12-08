"""Fill each shift's review queue up to capacity, and score what the queue caught."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score


def select_top_k(scores: np.ndarray, groups: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the k highest scores inside each group (ties broken by position)."""
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)
    chosen = np.zeros(len(scores), dtype=bool)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        order = idx[np.argsort(-scores[idx], kind="stable")]
        chosen[order[:k]] = True
    return chosen


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def queue_metrics(y: np.ndarray, scores: np.ndarray, groups: np.ndarray, k: int) -> dict:
    """Precision and recall of the per-shift top-k queues, pooled over the whole period."""
    y = np.asarray(y).astype(int)
    chosen = select_top_k(scores, groups, k)
    flagged = int(chosen.sum())
    caught = int(y[chosen].sum())
    total = int(y.sum())
    return {
        "capacity_per_shift": k,
        "flagged": flagged,
        "frauds_caught": caught,
        "frauds_total": total,
        "precision": caught / flagged if flagged else 0.0,
        "recall": caught / total if total else 0.0,
        "recall_ci95": list(wilson(caught, total)),
    }


def average_precision(y: np.ndarray, scores: np.ndarray) -> float:
    return float(average_precision_score(np.asarray(y).astype(int), np.asarray(scores, dtype=float)))


def percentile_against(reference: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Share of reference scores at or below each score; puts different models on one 0-1 scale."""
    ref = np.sort(np.asarray(reference, dtype=float))
    return np.searchsorted(ref, np.asarray(scores, dtype=float), side="right") / len(ref)


def rank_average(percentiles: list[np.ndarray]) -> np.ndarray:
    return np.mean(np.vstack(percentiles), axis=0)
