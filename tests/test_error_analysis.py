"""Per-slot error counting and worst-slot selection of the error analysis."""

import numpy as np
import pandas as pd
import pytest

from bora.evaluate.error_analysis import ErrorAccumulator, pick_worst


def test_accumulator_counts_and_rates():
    cm = np.array([[2, 2, 0], [1, 3, 2]])  # 3 = no data: ignored
    pred = np.array([[1, 0, 1], [0, 1, 1]], bool)
    acc = ErrorAccumulator(cm.shape)
    acc.add("2025-08-08T12:00", cm, pred, np.full(cm.shape, 30.0))
    row = acc.rows[0]
    assert (row["tp"], row["false_alarms"], row["missed"], row["labelled"]) == (2, 1, 1, 5)
    assert row["iou"] == pytest.approx(2 / 4)
    assert row["false_alarm_rate"] == pytest.approx(1 / 5)
    assert acc.false_alarms.tolist() == [[0, 0, 1], [0, 0, 0]]  # the no-data pixel never counts
    assert acc.missed.tolist() == [[0, 1, 0], [0, 0, 0]]


def test_pick_worst_skips_neighbouring_slots():
    times = pd.date_range("2025-08-08", periods=8, freq="h")
    table = pd.DataFrame(
        {"time": times, "model": "m", "iou": [0.5, 0.51, 0.9, 0.9, 0.9, 0.9, 0.9, 0.6]}
    )
    assert pick_worst(table, "m", n=2, min_gap_hours=3) == [times[0], times[7]]
