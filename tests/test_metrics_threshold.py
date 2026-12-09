"""Metrics (checked against hand-computed values), threshold baseline and split evaluation."""

import math

import numpy as np
import pytest
import xarray as xr

from bora.config import FeaturesConfig, load_seg_config
from bora.datasets.seg import DAY, NIGHT
from bora.evaluate.metrics import Confusion, Scoreboard, flat_metrics
from bora.evaluate.segmentation import evaluate_split
from bora.models.threshold import ThresholdModel, best_threshold, threshold_curve


def test_confusion_counts_and_scores_by_hand():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0], bool)
    c = Confusion.from_arrays(y_true, y_pred)
    assert (c.tp, c.fp, c.fn, c.tn) == (3, 1, 1, 5)
    s = c.scores()
    assert s["accuracy"] == pytest.approx(8 / 10)
    assert s["precision"] == pytest.approx(3 / 4)
    assert s["recall"] == pytest.approx(3 / 4)
    assert s["f1"] == pytest.approx(0.75)
    assert s["iou"] == pytest.approx(3 / 5)  # tp / (tp + fp + fn)
    assert s["cloudy_share"] == pytest.approx(0.4)


def test_confusion_adds_up_like_one_big_array():
    rng = np.random.default_rng(0)
    t, p = rng.random(1000) > 0.3, rng.random(1000) > 0.5
    split = Confusion.from_arrays(t[:400], p[:400]) + Confusion.from_arrays(t[400:], p[400:])
    assert split == Confusion.from_arrays(t, p)


def test_always_cloudy_has_high_accuracy_but_honest_iou():
    # the trap of imbalanced classes: 75% cloudy, model says "cloudy" everywhere
    y = np.array([1] * 75 + [0] * 25, bool)
    s = Confusion.from_arrays(y, np.ones_like(y)).scores()
    assert s["accuracy"] == pytest.approx(0.75)
    assert s["recall"] == 1.0
    assert s["iou"] == pytest.approx(0.75)  # IoU of cloud = 75/100: no better than the base rate


def test_undefined_scores_are_nan():
    s = Confusion.from_arrays(np.zeros(5, bool), np.zeros(5, bool)).scores()
    assert math.isnan(s["iou"]) and s["accuracy"] == 1.0


def test_scoreboard_splits_by_illumination():
    board = Scoreboard()
    y = np.array([1, 0, 1, 0], bool)
    p = np.array([1, 0, 0, 0], bool)
    ill = np.array([DAY, DAY, NIGHT, NIGHT], np.uint8)
    board.update(y, p, ill)
    r = board.results()
    assert r["all"]["pixels"] == 4 and r["twilight"]["pixels"] == 0
    assert r["day"]["iou"] == 1.0 and r["night"]["iou"] == 0.0
    flat = flat_metrics(r, "val_")
    assert flat["val_day_iou"] == 1.0 and "val_twilight_iou" not in flat  # NaN is not logged


def test_threshold_model_and_tuning():
    ir = np.array([210.0, 240.0, 262.0, 268.0, 285.0, 295.0])
    y = np.array([1, 1, 1, 1, 0, 0])
    assert list(ThresholdModel(265.0).predict(ir)) == [True, True, True, False, False, False]
    curve = threshold_curve(ir, y, np.arange(250.0, 300.0, 5.0))
    best = best_threshold(curve)
    assert 268.0 < best <= 285.0  # any threshold between the warmest cloud and the coldest clear
    assert best == 270.0  # ties broken towards the lower threshold
    assert curve[best].scores()["iou"] == 1.0


def test_evaluate_split_scores_every_labelled_pixel():
    nt, ny, nx = 3, 4, 5
    cm = np.zeros((nt, ny, nx), np.float32)
    cm[:, :2] = 2  # top half cloudy
    cm[0, 0, 0] = np.nan  # unwritten -> skipped
    sev = np.full((nt, 2, ny, nx), 290.0, np.float32)
    sev[:, 0][cm == 2] = 220.0  # cold where cloudy
    ds = xr.Dataset(
        {
            "seviri": (("time", "channel", "y", "x"), sev),
            "cloud_mask": (("time", "y", "x"), cm),
            "solar_zenith": (("time", "y", "x"), np.full((nt, ny, nx), 30.0, np.float32)),
        },
        coords={"channel": ["IR_108", "IR_120"]},
    )
    seg = load_seg_config().model_copy(
        update={"features": FeaturesConfig(channels=["IR_108"], extra=[])}
    )
    r = evaluate_split(lambda b: b.features[:, 0] < 250.0, ds, np.arange(nt), seg)
    assert r["all"]["pixels"] == nt * ny * nx - 1
    assert r["all"]["iou"] == 1.0 and r["day"]["pixels"] == r["all"]["pixels"]


def test_error_classes():
    from bora.evaluate.error_maps import CLEAR_OK, CLOUD_OK, FALSE_ALARM, MISSED, error_classes

    cm = np.array([2, 0, 1, 2, 3])
    pred = np.array([True, False, True, False, True])
    out = error_classes(cm, pred)
    assert list(out[:4]) == [CLOUD_OK, CLEAR_OK, FALSE_ALARM, MISSED]
    assert np.isnan(out[4])  # Cloud Mask "no data": not scored
