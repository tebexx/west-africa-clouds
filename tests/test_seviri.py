"""Checks on a real SEVIRI file. Skipped when no file has been downloaded (e.g. in CI)."""

import numpy as np
import pytest

pytest.importorskip("satpy")

from bora.config import load_area_config, load_data_config
from bora.preprocess.grid import build_area
from bora.preprocess.seviri import load_seviri_on_grid

DATA = load_data_config()
FILES = sorted(DATA.raw_dir.glob("seviri/*/*.nat"))

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not FILES, reason="no SEVIRI file downloaded"),
]


def test_seviri_on_grid_shape_and_physical_ranges():
    acfg = load_area_config()
    area = build_area(acfg)
    da = load_seviri_on_grid(FILES[0], area, DATA.channels, acfg.resampling)

    assert da.shape == (len(DATA.channels), area.height, area.width)
    assert da.dtype == np.float32
    assert not np.isnan(da.values).any()  # area is well inside the disk

    bt = da.sel(channel=["IR_039", "WV_062", "IR_108", "IR_120"]).values
    assert np.nanmin(bt) > 150 and np.nanmax(bt) < 350  # plausible brightness temperatures (K)
    refl = da.sel(channel=["VIS006", "VIS008", "IR_016"]).values
    assert np.nanmin(refl) > -5 and np.nanmax(refl) < 150  # reflectance (%)
