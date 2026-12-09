"""Binary segmentation metrics for the "cloudy" class, computed the same way for every model.

Everything is derived from the four confusion-matrix counts, which can simply be **added up**
over blocks of slots. A whole split (tens of millions of pixels) is therefore evaluated block by
block, never in memory at once, and the result is exact (no sampling).

Positive class = cloudy (label 1). Pixels without a label must be removed before counting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from bora.datasets.seg import ILLUMINATION_NAMES


@dataclass(frozen=True)
class Confusion:
    """Pixel counts: true/false positives/negatives (positive = cloudy)."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @classmethod
    def from_arrays(cls, y_true: np.ndarray, y_pred: np.ndarray) -> Confusion:
        t = np.asarray(y_true, dtype=bool)
        p = np.asarray(y_pred, dtype=bool)
        return cls(
            tp=int(np.count_nonzero(t & p)),
            fp=int(np.count_nonzero(~t & p)),
            fn=int(np.count_nonzero(t & ~p)),
            tn=int(np.count_nonzero(~t & ~p)),
        )

    def __add__(self, other: Confusion) -> Confusion:
        return Confusion(
            self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn
        )

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def scores(self) -> dict[str, float]:
        """Accuracy, precision, recall, F1 and IoU of the cloudy class (NaN when undefined)."""

        def ratio(a: int, b: int) -> float:
            return a / b if b else float("nan")

        precision = ratio(self.tp, self.tp + self.fp)  # of the pixels called cloudy, how many are
        recall = ratio(self.tp, self.tp + self.fn)  # of the cloudy pixels, how many were found
        return {
            "accuracy": ratio(self.tp + self.tn, self.n),
            "precision": precision,
            "recall": recall,
            "f1": ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
            "iou": ratio(self.tp, self.tp + self.fp + self.fn),
            "cloudy_share": ratio(self.tp + self.fn, self.n),  # base rate, for context
        }


class Scoreboard:
    """Accumulates confusion counts overall and per illumination class (day/twilight/night)."""

    def __init__(self) -> None:
        self.counts = {name: Confusion() for name in ("all", *ILLUMINATION_NAMES.values())}

    def update(self, y_true: np.ndarray, y_pred: np.ndarray, illumination: np.ndarray) -> None:
        self.counts["all"] += Confusion.from_arrays(y_true, y_pred)
        for code, name in ILLUMINATION_NAMES.items():
            m = illumination == code
            self.counts[name] += Confusion.from_arrays(y_true[m], y_pred[m])

    def results(self) -> dict[str, dict]:
        """``{group: {metric: value, ..., "counts": {...}, "pixels": n}}``."""
        return {
            g: {**c.scores(), "pixels": c.n, "counts": asdict(c)} for g, c in self.counts.items()
        }


def sweep(
    score: np.ndarray, label: np.ndarray, cutoffs: Sequence[float], cloudy_if: str = "above"
) -> dict[float, Confusion]:
    """Confusion counts for every cut-off applied to the same labelled pixels.

    ``score`` is any per-pixel number (a temperature, a cloud probability); a pixel is called
    cloudy when ``score >= cutoff`` (``cloudy_if="above"``) or ``score < cutoff`` ("below").
    """
    if cloudy_if not in ("above", "below"):
        raise ValueError("cloudy_if must be 'above' or 'below'")
    score = np.asarray(score, dtype=np.float32)
    y = np.asarray(label).astype(bool)
    above = cloudy_if == "above"
    return {float(c): Confusion.from_arrays(y, score >= c if above else score < c) for c in cutoffs}


def best_cutoff(curve: dict[float, Confusion], metric: str = "iou") -> float:
    """Cut-off with the highest ``metric``; ties go to the smallest cut-off."""
    return max(sorted(curve), key=lambda c: curve[c].scores()[metric])


def flat_metrics(results: dict[str, dict], prefix: str = "") -> dict[str, float]:
    """``{"test_night_iou": 0.81, ...}``: the shape MLflow ``log_metrics`` wants."""
    keys = ("accuracy", "precision", "recall", "f1", "iou")
    return {
        f"{prefix}{group}_{k}": float(v[k])
        for group, v in results.items()
        for k in keys
        if not np.isnan(v[k])
    }
