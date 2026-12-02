"""Target grid for the data cube, built from ``configs/area.yaml``.

The bbox is given in lon/lat, but the grid lives in an equal-area projection (LAEA). A lon/lat
rectangle becomes a slightly curved shape once projected, so we project points along the whole
boundary and take their bounding box: the grid then covers the full bbox, with a thin margin.
"""

from __future__ import annotations

import math

import numpy as np
from pyproj import CRS, Transformer
from pyresample import AreaDefinition, create_area_def

from bora.config import AreaConfig


def projected_extent(cfg: AreaConfig, n: int = 200) -> tuple[float, float, float, float]:
    """Projected (x_min, y_min, x_max, y_max) covering the bbox, snapped to the resolution."""
    lon_min, lat_min, lon_max, lat_max = cfg.bbox
    lons = np.concatenate(
        [
            np.linspace(lon_min, lon_max, n),
            np.full(n, lon_max),
            np.linspace(lon_max, lon_min, n),
            np.full(n, lon_min),
        ]
    )
    lats = np.concatenate(
        [
            np.full(n, lat_min),
            np.linspace(lat_min, lat_max, n),
            np.full(n, lat_max),
            np.linspace(lat_max, lat_min, n),
        ]
    )
    to_proj = Transformer.from_crs(
        CRS.from_epsg(4326), CRS.from_user_input(cfg.crs), always_xy=True
    )
    x, y = to_proj.transform(lons, lats)
    r = cfg.resolution_m
    # Snap outwards to whole pixels so that the pixel count is an integer
    return (
        math.floor(x.min() / r) * r,
        math.floor(y.min() / r) * r,
        math.ceil(x.max() / r) * r,
        math.ceil(y.max() / r) * r,
    )


def build_area(cfg: AreaConfig) -> AreaDefinition:
    """pyresample AreaDefinition for the study area."""
    return create_area_def(
        cfg.area_id,
        cfg.crs,
        area_extent=projected_extent(cfg),
        resolution=cfg.resolution_m,
        description=cfg.description,
    )
