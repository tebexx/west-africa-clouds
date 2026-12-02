"""Checks on a real Cloud Mask file. Skipped when no file has been downloaded (e.g. in CI)."""

import numpy as np
import pytest

pytest.importorskip("satpy")

from bora.config import load_area_config, load_data_config
from bora.preprocess.clm import CLASS_NAMES, CLOUDY, load_clm_on_grid
from bora.preprocess.grid import build_area

FILES = sorted(load_data_config().raw_dir.glob("clm/*/*.grb"))

pytestmark = [pytest.mark.data, pytest.mark.skipif(not FILES, reason="no CLM file downloaded")]


def test_clm_on_grid_has_only_known_classes():
    acfg = load_area_config()
    area = build_area(acfg)
    clm = load_clm_on_grid(FILES[0], area, acfg.resampling)

    assert clm.shape == (area.height, area.width)
    assert clm.dtype == np.uint8
    assert set(np.unique(clm.values)) <= set(CLASS_NAMES)
    assert (clm.values == CLOUDY).any()
