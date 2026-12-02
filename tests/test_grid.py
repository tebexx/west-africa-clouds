import numpy as np
import pytest

pytest.importorskip("pyresample")  # part of the "data" extra

from bora.config import load_area_config
from bora.preprocess.grid import build_area


def test_area_covers_bbox_with_square_pixels():
    cfg = load_area_config()
    area = build_area(cfg)

    assert area.pixel_size_x == pytest.approx(cfg.resolution_m)
    assert area.pixel_size_y == pytest.approx(cfg.resolution_m)

    # Every corner of the lon/lat bbox must fall inside the grid
    lon_min, lat_min, lon_max, lat_max = cfg.bbox
    for lon, lat in [
        (lon_min, lat_min),
        (lon_min, lat_max),
        (lon_max, lat_min),
        (lon_max, lat_max),
    ]:
        col, row = area.get_array_indices_from_lonlat(lon, lat)  # pyresample returns (x, y)
        assert 0 <= row < area.height and 0 <= col < area.width


def test_area_is_small_enough_for_cpu():
    area = build_area(load_area_config())
    lons, lats = area.get_lonlats()
    assert area.height * area.width < 200_000
    assert np.isfinite(lons).all() and np.isfinite(lats).all()
