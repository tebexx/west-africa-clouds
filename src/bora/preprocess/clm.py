"""Read one MSG Cloud Mask (CLM, GRIB) file and put it on the study-area grid.

Class codes, as declared in the file metadata (``flag_values`` / ``flag_meanings``):
0 = clear sky over water, 1 = clear sky over land, 2 = cloudy, 3 = no data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr
from pyresample import AreaDefinition
from satpy import Scene

from bora.config import ResamplingConfig

READER = "seviri_l2_grib"
DATASET = "cloud_mask"
CLEAR_WATER, CLEAR_LAND, CLOUDY, NO_DATA = 0, 1, 2, 3
CLASS_NAMES = {
    CLEAR_WATER: "clear sky over water",
    CLEAR_LAND: "clear sky over land",
    CLOUDY: "cloudy",
    NO_DATA: "no data",
}


def load_clm_on_grid(
    path: Path | str,
    area: AreaDefinition,
    resampling: ResamplingConfig | None = None,
) -> xr.DataArray:
    """Return the cloud-mask classes on ``area`` as a ``(y, x)`` uint8 array.

    Nearest neighbour is forced: averaging class codes would be meaningless.
    Pixels with no source data within the radius are set to ``NO_DATA``.
    """
    resampling = resampling or ResamplingConfig()
    scn = Scene(reader=READER, filenames=[str(path)])
    scn.load([DATASET])
    local = scn.resample(
        area, resampler="nearest", radius_of_influence=resampling.radius_of_influence_m
    )
    values = local[DATASET].values
    classes = np.where(np.isfinite(values), values, NO_DATA).astype(np.uint8)
    da = xr.DataArray(classes, dims=("y", "x"), name="cloud_mask")
    da.attrs = {
        "time": str(scn.start_time),
        "flag_values": list(CLASS_NAMES),
        "flag_meanings": list(CLASS_NAMES.values()),
        "source_file": Path(path).name,
    }
    return da
