"""Baseline 1: a physical threshold on the IR10.8 brightness temperature.

"Cloudy if colder than T": the simplest rule a meteorologist would try first. It needs no
training data, only the choice of T, which is made on the **validation** days (never on test).
Its job is to be the yardstick: a learned model is only worth it if it clearly beats this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bora.evaluate.metrics import Confusion


@dataclass(frozen=True)
class ThresholdModel:
    ir108_k: float  # pixels colder than this are called cloudy

    def predict(self, ir108: np.ndarray) -> np.ndarray:
        """Boolean cloud mask, same shape as ``ir108`` (brightness temperature in K)."""
        return np.asarray(ir108) < self.ir108_k


def threshold_curve(
    ir108: np.ndarray, label: np.ndarray, candidates: np.ndarray
) -> dict[float, Confusion]:
    """Confusion counts of every candidate threshold on the same labelled pixels.

    ``ir108`` and ``label`` are flat arrays of labelled pixels only (label 1 = cloudy).
    """
    ir108 = np.asarray(ir108, dtype=np.float32)
    y = np.asarray(label).astype(bool)
    return {float(t): Confusion.from_arrays(y, ir108 < t) for t in candidates}


def best_threshold(curve: dict[float, Confusion], metric: str = "iou") -> float:
    """Candidate with the highest ``metric``; ties go to the lower (more conservative) threshold."""
    return max(sorted(curve), key=lambda t: curve[t].scores()[metric])
