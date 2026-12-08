import numpy as np
import pandas as pd
import pytest

from anomaly_detection_for_transactions.data import COLUMNS, add_features, load_arff, shift_ids, time_split
from anomaly_detection_for_transactions.queue import (
    percentile_against,
    queue_metrics,
    rank_average,
    select_top_k,
    select_with_reserve,
    wilson,
)
from anomaly_detection_for_transactions.reasons import describe_position, reasons_for, sentence


def frame(times, classes):
    df = pd.DataFrame({c: 0.0 for c in COLUMNS[1:-1]}, index=range(len(times)))
    df["Time"] = times
    df["Class"] = classes
    return add_features(df[COLUMNS])


def test_time_split_is_ordered_and_disjoint():
    df = frame([3600 * h for h in [30, 1, 40, 25, 27, 36]], [0, 1, 0, 0, 1, 0])
    s = time_split(df, 26, 36)
    assert s.train["Time"].max() < s.valid["Time"].min()
    assert s.valid["Time"].max() < s.test["Time"].min()
    assert len(s.train) + len(s.valid) + len(s.test) == len(df)
    assert list(s.test["Time"] / 3600) == [36, 40]


def test_time_split_rejects_bad_boundaries():
    with pytest.raises(ValueError):
        time_split(frame([0], [0]), 10, 5)


def test_hour_feature_wraps_after_a_day():
    df = frame([0, 3600 * 23.5, 3600 * 25], [0, 0, 0])
    assert list(df["hour"]) == [0, 23, 1]


def test_shift_ids():
    assert list(shift_ids(np.array([0, 3599, 4 * 3600, 9 * 3600]), 4)) == [0, 0, 1, 2]


def test_select_top_k_per_group():
    scores = np.array([0.1, 0.9, 0.5, 0.8, 0.2, 0.3])
    groups = np.array([0, 0, 0, 1, 1, 1])
    assert list(select_top_k(scores, groups, 2)) == [False, True, True, True, False, True]


def test_select_top_k_when_group_smaller_than_k():
    assert select_top_k(np.array([1.0, 2.0]), np.array([0, 0]), 5).all()


def test_queue_metrics_counts():
    y = np.array([1, 0, 0, 1, 0, 1])
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.7, 0.6])
    groups = np.array([0, 0, 0, 1, 1, 1])
    m = queue_metrics(y, scores, groups, 1)
    assert m["flagged"] == 2 and m["frauds_caught"] == 1 and m["frauds_total"] == 3
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(1 / 3)


def test_wilson_contains_point_and_is_bounded():
    lo, hi = wilson(30, 100)
    assert 0 <= lo < 0.3 < hi <= 1
    assert wilson(0, 0) == (0.0, 0.0)


def test_percentile_and_rank_average():
    ref = np.array([1.0, 2.0, 3.0, 4.0])
    assert list(percentile_against(ref, np.array([0.0, 2.0, 9.0]))) == [0.0, 0.5, 1.0]
    assert list(rank_average([np.array([0.2, 1.0]), np.array([0.4, 0.0])])) == pytest.approx([0.3, 0.5])


def test_describe_position():
    ref = np.arange(1000, dtype=float)
    assert describe_position(5000, ref) == "higher than 99.9% of normal transactions"
    assert describe_position(-1, ref) == "lower than 99.9% of normal transactions"


def test_reasons_keep_only_features_that_raised_the_score():
    normal = pd.DataFrame({"Amount": np.linspace(0, 100, 101), "V1": np.linspace(-1, 1, 101)})
    row = pd.Series({"Amount": 500.0, "V1": 0.0})
    out = reasons_for(row, np.array([2.0, -1.0, -5.0]), ["Amount", "V1"], normal)
    assert [r["feature"] for r in out] == ["Amount"]
    assert out[0]["sentence"].startswith("The amount, 500.00, is higher than")


def test_hour_sentence_names_quiet_hours():
    ref = np.array([10] * 99 + [3])
    assert "a quiet hour" in sentence("hour", 3, ref)
    assert "a quiet hour" not in sentence("hour", 10, ref)


def test_load_arff(tmp_path):
    header = "@relation t\n" + "".join(f"@attribute {c} numeric\n" for c in COLUMNS[:-1])
    header += "@attribute Class {'0','1'}\n@data\n"
    row = ",".join(["1"] * 30) + ",'1'\n"
    p = tmp_path / "t.arff"
    p.write_text(header + row + row)
    df = load_arff(p)
    assert df.shape == (2, 31) and df["Class"].tolist() == [1, 1]


def test_select_with_reserve_keeps_places_for_the_second_score():
    primary = np.array([0.9, 0.8, 0.7, 0.1, 0.2])
    secondary = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    chosen = select_with_reserve(primary, secondary, np.zeros(5), k=3, reserve_share=0.1)
    assert list(chosen) == [True, True, False, False, True]
