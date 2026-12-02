"""Read one SEVIRI Level 1.5 Native file and put it on the study-area grid.

satpy calibrates the raw counts to physical quantities:
- solar channels (VIS006, VIS008, IR_016): reflectance in %
- thermal channels (IR_039 ... IR_134): brightness temperature in K
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr
from pyresample import AreaDefinition
from satpy import Scene

from bora.config import ResamplingConfig

READER = "seviri_l1b_native"


def load_seviri_on_grid(
    path: Path | str,
    area: AreaDefinition,
    channels: list[str],
    resampling: ResamplingConfig | None = None,
) -> xr.DataArray:
    """Return a ``(channel, y, x)`` float32 array of the requested channels on ``area``.

    Attributes keep the scan start/end time and, per channel, the physical unit.
    """
    resampling = resampling or ResamplingConfig()
    scn = Scene(reader=READER, filenames=[str(path)])
    scn.load(channels)
    local = scn.resample(
        area,
        resampler=resampling.method,
        radius_of_influence=resampling.radius_of_influence_m,
    )
    stacked = xr.concat(
        [local[c].astype(np.float32).drop_vars(["crs"], errors="ignore") for c in channels],
        dim=xr.Variable("channel", channels),
    )
    stacked = stacked.drop_vars([v for v in stacked.coords if v not in ("channel", "y", "x")])
    stacked.attrs = {
        "start_time": str(scn.start_time),
        "end_time": str(scn.end_time),
        "units": [str(local[c].attrs.get("units", "")) for c in channels],
        "calibration": [str(local[c].attrs.get("calibration", "")) for c in channels],
        "source_file": Path(path).name,
    }
    stacked.name = "seviri"
    return stacked.compute()
