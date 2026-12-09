"""Gradient-boosting baseline on synthetic pixels (fast, no cube needed)."""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from bora.config import GBMConfig
from bora.evaluate.metrics import best_cutoff, sweep
from bora.models.gbm import fit_gbm, learning_curve, predict_proba_image


def _pixels(n, rng):
    # cloudy pixels are cold in feature 0 and bright in feature 1; feature 2 is noise
    y = rng.random(n) < 0.6
    X = np.column_stack(
        [
            np.where(y, 250.0, 290.0) + rng.normal(0, 8, n),
            np.where(y, 60.0, 10.0) + rng.normal(0, 10, n),
            rng.normal(0, 1, n),
        ]
    ).astype(np.float32)
    return X, y.astype(np.uint8)


def test_fit_predict_and_learning_curve():
    rng = np.random.default_rng(0)
    X, y = _pixels(4000, rng)
    Xv, yv = _pixels(1000, rng)
    cfg = GBMConfig(max_iter=50, n_iter_no_change=5)
    model = fit_gbm(X, y, Xv, yv, cfg, seed=0)
    assert 1 <= model.n_iter_ <= 50

    lc = learning_curve(model)
    assert len(lc["train"]) == len(lc["val"]) == model.n_iter_ + 1  # + the starting point
    assert lc["val"][-1] < lc["val"][0]  # the trees helped

    # image-shaped input (time, feature, y, x) -> (time, y, x) probabilities in [0, 1]
    img = np.moveaxis(Xv[:24].reshape(2, 3, 4, 3), -1, 1)
    p = predict_proba_image(model, img)
    assert p.shape == (2, 3, 4) and ((p >= 0) & (p <= 1)).all()
    assert np.allclose(p.ravel(), model.predict_proba(Xv[:24])[:, 1], atol=1e-6)

    curve = sweep(model.predict_proba(Xv)[:, 1], yv, np.arange(0.1, 0.95, 0.1), "above")
    assert curve[best_cutoff(curve)].scores()["iou"] > 0.9


def test_sweep_direction():
    s = np.array([0.1, 0.4, 0.6, 0.9])
    y = np.array([0, 0, 1, 1])
    assert sweep(s, y, [0.5], "above")[0.5].scores()["iou"] == 1.0
    assert sweep(s, y, [0.5], "below")[0.5].scores()["iou"] == 0.0
    with pytest.raises(ValueError):
        sweep(s, y, [0.5], "sideways")
