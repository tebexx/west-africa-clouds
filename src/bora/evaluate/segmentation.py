"""Evaluate any cloud-segmentation model on a whole split, the same way for every model.

A model is just a function ``Block -> boolean cloud mask (t, y, x)``. Every labelled pixel of every
slot of the split is scored (no sampling); pixels without a label are skipped.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import xarray as xr

from bora.config import SegConfig
from bora.datasets.seg import Block, iter_blocks
from bora.evaluate.metrics import Scoreboard

Predictor = Callable[[Block], np.ndarray]


def evaluate_split(
    predict: Predictor, ds: xr.Dataset, time_idx: np.ndarray, seg: SegConfig
) -> dict:
    """Metrics overall and per illumination class: see :meth:`Scoreboard.results`."""
    board = Scoreboard()
    for block in iter_blocks(
        ds, time_idx, seg.features.channels, seg.features.extra, seg.day_night
    ):
        pred = np.asarray(predict(block), dtype=bool)
        ok = ~np.isnan(block.label)
        board.update(block.label[ok].astype(bool), pred[ok], block.illumination[ok])
    return board.results()
