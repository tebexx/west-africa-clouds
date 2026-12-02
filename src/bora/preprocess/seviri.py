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
    area_scan_time = _area_scan_time(scn[channels[0]], area)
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
        "area_scan_time": str(area_scan_time),
        "units": [str(local[c].attrs.get("units", "")) for c in channels],
        "calibration": [str(local[c].attrs.get("calibration", "")) for c in channels],
        "source_file": Path(path).name,
    }
    stacked.name = "seviri"
    return stacked.compute()


def _area_scan_time(native: xr.DataArray, area: AreaDefinition) -> np.datetime64:
    """Mean acquisition time of the image lines that cover ``area``.

    SEVIRI scans the disk line by line from south to north over ~12 minutes, so a given region
    is observed several minutes after the nominal slot time (~8 min for the Senegal coast).
    """
    lons, lats = area.get_lonlats()
    corners_lon = [lons[0, 0], lons[0, -1], lons[-1, 0], lons[-1, -1]]
    corners_lat = [lats[0, 0], lats[0, -1], lats[-1, 0], lats[-1, -1]]
    _, rows = native.attrs["area"].get_array_indices_from_lonlat(corners_lon, corners_lat)
    acq = native.coords["acq_time"].values[int(np.min(rows)) : int(np.max(rows)) + 1]
    acq = acq[~np.isnat(acq)]
    return acq.astype("datetime64[ms]").astype(np.int64).mean().astype("datetime64[ms]")
