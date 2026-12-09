"""Task A data preparation on synthetic arrays (no cube or download needed)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError

from bora.config import DayNightConfig, SplitConfig, load_seg_config
from bora.datasets.seg import (
    DAY,
    NIGHT,
    TWILIGHT,
    build_features,
    cloud_label,
    feature_names,
    illumination,
    sample_pixels,
    split_time_indices,
)

CHANNELS = ["IR_039", "IR_108", "IR_120"]


def test_repo_split_is_valid_and_has_gaps():
    split = load_seg_config().split
    all_days = set(split.train_days) | set(split.val_days) | set(split.test_days)
    assert date(2025, 8, 7) not in all_days and date(2025, 9, 2) not in all_days


def test_split_rejects_overlap():
    with pytest.raises(ValidationError):
        SplitConfig(
            train_days=[date(2025, 8, 4)],
            val_days=[date(2025, 8, 4)],
            test_days=[date(2025, 8, 5)],
        )


def test_split_time_indices_by_day():
    times = pd.date_range("2025-08-04", "2025-08-07", freq="6h", inclusive="left")  # 3 days x 4
    split = SplitConfig(
        train_days=[date(2025, 8, 4)], val_days=[date(2025, 8, 6)], test_days=[date(2025, 8, 5)]
    )
    idx = split_time_indices(times, split)
    assert list(idx["train"]) == [0, 1, 2, 3]
    assert list(idx["test"]) == [4, 5, 6, 7]
    assert list(idx["val"]) == [8, 9, 10, 11]


def test_cloud_label():
    cm = np.array([0, 1, 2, 3, np.nan])
    lab = cloud_label(cm)
    assert list(lab[:3]) == [0, 0, 1]
    assert np.isnan(lab[3:]).all()


def test_illumination():
    ill = illumination(np.array([30.0, 80.0, 85.0, 90.0, 120.0]), DayNightConfig())
    assert list(ill) == [DAY, DAY, TWILIGHT, NIGHT, NIGHT]


def test_build_features_order_and_differences():
    sev = np.stack([np.full((2, 2), v) for v in (290.0, 280.0, 278.0)])  # IR_039, IR_108, IR_120
    sza = np.full((2, 2), 40.0)
    extra = ["solar_zenith", "ir108_minus_ir120", "ir039_minus_ir108"]
    f = build_features(sev, CHANNELS, sza, ["IR_108"], extra)
    assert feature_names(["IR_108"], extra) == ["IR_108", *extra]
    assert f.shape == (4, 2, 2)
    assert np.allclose(f[:, 0, 0], [280.0, 40.0, 2.0, 10.0])
    with pytest.raises(ValueError):
        feature_names(["IR_108"], ["not_a_feature"])


def _tiny_cube(nt=4, ny=3, nx=5):
    rng = np.random.default_rng(0)
    cm = rng.integers(0, 3, size=(nt, ny, nx)).astype(np.float32)
    cm[0, 0, 0] = 3  # no data
    cm[1, 0, :] = np.nan  # unwritten row
    sev = rng.uniform(270, 300, (nt, 3, ny, nx)).astype(np.float32)
    sev[:, 1][cm == 2] = 220.0  # IR_108 marks cloudy pixels, to check feature/label alignment
    return xr.Dataset(
        {
            "seviri": (("time", "channel", "y", "x"), sev),
            "cloud_mask": (("time", "y", "x"), cm),
            "solar_zenith": (("time", "y", "x"), np.full((nt, ny, nx), 100.0, np.float32)),
        },
        coords={"channel": CHANNELS},
    )


def test_sample_pixels_keeps_only_labelled_and_is_reproducible():
    ds = _tiny_cube()
    kw = {
        "channels": CHANNELS,
        "extra": ["ir108_minus_ir120"],
        "day_night": DayNightConfig(),
        "seed": 1,
        "slots_per_read": 3,  # forces two reads
    }
    full = sample_pixels(ds, np.arange(4), max_pixels=None, **kw)
    n_labelled = int(np.isin(ds["cloud_mask"].values, (0, 1, 2)).sum())
    assert full.X.shape == (n_labelled, 4)
    assert set(np.unique(full.y)) <= {0, 1}
    assert (full.illumination == NIGHT).all()
    # each row's features come from the same pixel as its label (cloudy <=> IR_108 == 220 K)
    assert np.array_equal(full.X[:, 1] == 220.0, full.y == 1)
    assert np.allclose(full.X[:, 3], full.X[:, 1] - full.X[:, 2])

    a = sample_pixels(ds, np.arange(4), max_pixels=20, **kw)
    b = sample_pixels(ds, np.arange(4), max_pixels=20, **kw)
    assert len(a.y) == 20 and np.array_equal(a.X, b.X)
