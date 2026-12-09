"""Baseline 2: gradient-boosted trees on the features of one pixel at a time.

The model sees the 14 features of a single pixel (11 SEVIRI channels, solar zenith angle and two
channel differences) and outputs a cloud probability. It learns its own combinations of
"thresholds" from millions of labelled pixels, but it cannot see the neighbouring pixels: that
is what the U-Net adds.

Gradient boosting = many small decision trees added one after the other, each one fitted to
correct the mistakes of the trees before it. The number of trees is decided by **early stopping
on the validation day**: training stops when the validation loss has not improved for
``n_iter_no_change`` trees, so the model does not keep fitting details of the training days.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from bora.config import GBMConfig


def fit_gbm(
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: GBMConfig,
    seed: int,
) -> HistGradientBoostingClassifier:
    """Fit with early stopping on the given validation pixels (never a random share of train:
    those pixels would come from the same slots as the training ones)."""
    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=cfg.learning_rate,
        max_iter=cfg.max_iter,
        max_leaf_nodes=cfg.max_leaf_nodes,
        early_stopping=True,
        scoring="loss",
        n_iter_no_change=cfg.n_iter_no_change,
        random_state=seed,
    )
    return model.fit(X, y, X_val=X_val, y_val=y_val)


def predict_proba_image(model: HistGradientBoostingClassifier, features: np.ndarray) -> np.ndarray:
    """Cloud probability for image-shaped features (..., feature, y, x) -> (..., y, x)."""
    f = np.moveaxis(np.asarray(features), -3, -1)  # (..., y, x, feature)
    flat = f.reshape(-1, f.shape[-1])
    proba = model.predict_proba(flat)[:, 1]
    return proba.reshape(f.shape[:-1]).astype(np.float32)


def learning_curve(model: HistGradientBoostingClassifier) -> dict[str, np.ndarray]:
    """Log-loss on train and validation after each tree (lower = better).

    Position 0 is the starting point (a constant prediction, before any tree). scikit-learn
    stores the *negative* loss as a score; the sign is flipped back here.
    """
    return {"train": -np.asarray(model.train_score_), "val": -np.asarray(model.validation_score_)}
