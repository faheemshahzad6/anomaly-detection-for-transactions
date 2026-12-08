"""Stage 4: fill each shift's queue from every scorer and measure what it caught; write example reasons."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from anomaly_detection_for_transactions import models, queue
from anomaly_detection_for_transactions.data import FEATURES, shift_ids
from anomaly_detection_for_transactions.reasons import reasons_for
from anomaly_detection_for_transactions.run import (
    CAPACITIES,
    MAIN_CAPACITY,
    ROOT,
    SHIFT_HOURS,
    SMOKE,
    WORK,
    environment,
    write_json,
)

SCORERS = {
    "amount": "Amount rule (largest amounts first)",
    "iforest": "Isolation forest (no labels)",
    "iforest_pca": "Isolation forest on the 28 components only (no labels)",
    "ecod": "ECOD (no labels)",
    "lgbm": "LightGBM (trained on labels)",
    "combined": "Rank average of isolation forest and LightGBM",
    "combined3": "Rank average of isolation forest, ECOD and LightGBM",
}
RESERVE_SHARE = 0.1
RESERVE_LABEL = "LightGBM queue with 10% of places kept for the isolation forest's top picks"


def load_scores() -> dict[str, dict[str, np.ndarray]]:
    raw = {}
    for name in ("amount", "iforest", "iforest_pca", "ecod", "lgbm"):
        with np.load(WORK / f"scores_{name}.npz") as z:
            raw[name] = {"valid": z["valid"], "test": z["test"]}
    # Each score becomes its percentile among the validation scores (no labels used), so they share a scale.
    pct = {n: {p: queue.percentile_against(raw[n]["valid"], raw[n][p]) for p in ("valid", "test")} for n in raw}
    raw["combined"] = {p: queue.rank_average([pct["iforest"][p], pct["lgbm"][p]]) for p in ("valid", "test")}
    raw["combined3"] = {p: queue.rank_average([pct["iforest"][p], pct["ecod"][p], pct["lgbm"][p]])
                        for p in ("valid", "test")}
    return raw


def period_metrics(df: pd.DataFrame, scores: dict[str, np.ndarray]) -> dict:
    y = df["Class"].to_numpy()
    shifts = shift_ids(df["Time"].to_numpy(), SHIFT_HOURS)
    out = {"transactions": len(df), "frauds": int(y.sum()), "shifts": len(np.unique(shifts)),
           "random_expected_precision": float(y.mean()), "scorers": {}}
    for name, s in scores.items():
        out["scorers"][name] = {
            "label": SCORERS[name],
            "average_precision": queue.average_precision(y, s),
            "queues": [queue.queue_metrics(y, s, shifts, k) for k in CAPACITIES],
        }
    out["scorers"]["reserve"] = {
        "label": RESERVE_LABEL,
        "average_precision": None,
        "queues": [queue.mask_metrics(y, queue.select_with_reserve(scores["lgbm"], scores["iforest"], shifts, k,
                                                                    RESERVE_SHARE), k) for k in CAPACITIES],
    }
    out["per_shift"] = per_shift(df, scores)
    return out


def per_shift(df: pd.DataFrame, scores: dict[str, np.ndarray]) -> list[dict]:
    y = df["Class"].to_numpy()
    shifts = shift_ids(df["Time"].to_numpy(), SHIFT_HOURS)
    rows = []
    for g in np.unique(shifts):
        m = shifts == g
        row = {"shift": int(g), "hours": [max(float(g * SHIFT_HOURS), round(float(df["Time"].min()) / 3600)),
                                         float((g + 1) * SHIFT_HOURS)],
               "transactions": int(m.sum()), "frauds": int(y[m].sum()), "caught": {}}
        for name in ("iforest", "lgbm", "combined"):
            chosen = queue.select_top_k(scores[name][m], np.zeros(int(m.sum())), MAIN_CAPACITY)
            row["caught"][name] = int(y[m][chosen].sum())
        rows.append(row)
    return rows


def overlap(df: pd.DataFrame, scores: dict[str, np.ndarray], a: str, b: str, k: int) -> dict:
    y = df["Class"].to_numpy().astype(bool)
    shifts = shift_ids(df["Time"].to_numpy(), SHIFT_HOURS)
    ca = queue.select_top_k(scores[a], shifts, k) & y
    cb = queue.select_top_k(scores[b], shifts, k) & y
    return {"pair": [a, b], "capacity_per_shift": k, "both": int((ca & cb).sum()),
            "only_first": int((ca & ~cb).sum()), "only_second": int((~ca & cb).sum()),
            "neither": int((y & ~ca & ~cb).sum())}


def examples(train: pd.DataFrame, test: pd.DataFrame, combined: np.ndarray) -> list[dict]:
    model_dir = WORK if SMOKE else ROOT / "models"
    booster = lgb.Booster(model_file=str(model_dir / "lgbm.txt"))
    shifts = shift_ids(test["Time"].to_numpy(), SHIFT_HOURS)
    chosen = queue.select_top_k(combined, shifts, MAIN_CAPACITY)
    normal = train[train["Class"] == 0]
    idx = np.flatnonzero(chosen)
    idx = idx[np.argsort(-combined[idx], kind="stable")]
    frauds = [i for i in idx if test["Class"].iat[i] == 1][:3]
    alarms = [i for i in idx if test["Class"].iat[i] == 0][:2]
    contrib = models.lgbm_contributions(booster, test.iloc[frauds + alarms][FEATURES])
    out = []
    for row_i, i in enumerate(frauds + alarms):
        row = test.iloc[i]
        in_shift = np.flatnonzero(shifts == shifts[i])
        position = int(np.sum(combined[in_shift] > combined[i])) + 1
        out.append({
            "test_row": int(i),
            "hours_since_start": round(float(row["Time"]) / 3600, 2),
            "shift": int(shifts[i]),
            "queue_position": position,
            "combined_score": round(float(combined[i]), 4),
            "actual": "fraud" if row["Class"] == 1 else "not fraud",
            "reasons": reasons_for(row, contrib[row_i], FEATURES, normal),
        })
    return out


def reason_counts(test: pd.DataFrame, combined: np.ndarray) -> dict:
    """How often each feature is among the top three raising contributions, across the whole test queue."""
    model_dir = WORK if SMOKE else ROOT / "models"
    booster = lgb.Booster(model_file=str(model_dir / "lgbm.txt"))
    chosen = queue.select_top_k(combined, shift_ids(test["Time"].to_numpy(), SHIFT_HOURS), MAIN_CAPACITY)
    contrib = models.lgbm_contributions(booster, test[chosen][FEATURES])[:, : len(FEATURES)]
    counts: dict[str, int] = {}
    for row in contrib:
        for i in np.argsort(-row)[:3]:
            if row[i] > 0:
                counts[FEATURES[i]] = counts.get(FEATURES[i], 0) + 1
    return {"flagged": int(chosen.sum()), "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}


def main() -> None:
    train = pd.read_pickle(WORK / "train.pkl")
    valid = pd.read_pickle(WORK / "valid.pkl")
    test = pd.read_pickle(WORK / "test.pkl")
    scores = load_scores()
    result = {
        "shift_hours": SHIFT_HOURS,
        "capacities_per_shift": CAPACITIES,
        "main_capacity_per_shift": MAIN_CAPACITY,
        "valid": period_metrics(valid, {n: s["valid"] for n, s in scores.items()}),
        "test": period_metrics(test, {n: s["test"] for n, s in scores.items()}),
        "overlap_test": [overlap(test, {n: s["test"] for n, s in scores.items()}, "iforest", "lgbm", MAIN_CAPACITY),
                         overlap(test, {n: s["test"] for n, s in scores.items()}, "ecod", "lgbm", MAIN_CAPACITY)],
        "environment": environment(),
    }
    write_json("eval.json", result)
    write_json("reason_examples.json", {"capacity_per_shift": MAIN_CAPACITY, "queue": "combined",
                                        "examples": examples(train, test, scores["combined"]["test"]),
                                        "top3_feature_counts": reason_counts(test, scores["combined"]["test"])})
    for n, s in result["test"]["scorers"].items():
        q = next(q for q in s["queues"] if q["capacity_per_shift"] == MAIN_CAPACITY)
        ap = "-" if s["average_precision"] is None else f"{s['average_precision']:.3f}"
        print(f"{n:11s} AP {ap}  caught {q['frauds_caught']}/{q['frauds_total']}"
              f"  precision {q['precision']:.3f}")


if __name__ == "__main__":
    main()
