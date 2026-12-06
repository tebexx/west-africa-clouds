"""The Zarr data cube: one store holding every timestep of every study period.

Layout::

    seviri        (time, channel, y, x)  float32   reflectance (%) / brightness temperature (K)
    cloud_mask    (time, y, x)           uint8     CLM classes (stored fill 255 -> NaN when read)
    solar_zenith  (time, y, x)           float32   degrees (>90 = night)
    scan_time     (time)                 datetime  when SEVIRI actually observed the area
    present       (time)                 bool      True once the timestep has been written
    lat, lon      (y, x)                 float32   pixel centres
    x, y          projected coordinates (m) in the LAEA grid

The time axis is created up-front from the expected 15-min slots of each period, and each
timestep is written into its own slot ("region write"). This makes the build resumable (skip
slots already ``present``) and safe to run in parallel (one chunk = one timestep, so two
workers never write the same chunk).
"""

from __future__ import annotations

from pathlib import Path

import dask.array as dsa
import numpy as np
import pandas as pd
import xarray as xr
from pyorbital import astronomy
from pyresample import AreaDefinition

from bora.config import Period

CLM_FILL = 255


def expected_times(periods: list[Period], step_minutes: int = 15) -> pd.DatetimeIndex:
    """Nominal slot times of all periods (start inclusive, end exclusive)."""
    parts = [
        pd.date_range(p.start, p.end, freq=f"{step_minutes}min", inclusive="left") for p in periods
    ]
    return parts[0].append(parts[1:]) if len(parts) > 1 else parts[0]


def create_cube(
    path: Path, area: AreaDefinition, channels: list[str], times: pd.DatetimeIndex
) -> None:
    """Write the cube metadata and coordinates (no data yet). No-op if it already exists."""
    if path.exists():
        return
    ny, nx, nt, nc = area.height, area.width, len(times), len(channels)
    lons, lats = area.get_lonlats()
    x, y = area.get_proj_coords()

    def lazy(shape, chunks, fill, dtype):
        return dsa.full(shape, fill, chunks=chunks, dtype=dtype)

    ds = xr.Dataset(
        {
            "seviri": (
                ("time", "channel", "y", "x"),
                lazy((nt, nc, ny, nx), (1, nc, ny, nx), np.nan, np.float32),
            ),
            "cloud_mask": (("time", "y", "x"), lazy((nt, ny, nx), (1, ny, nx), CLM_FILL, np.uint8)),
            "solar_zenith": (
                ("time", "y", "x"),
                lazy((nt, ny, nx), (1, ny, nx), np.nan, np.float32),
            ),
            "scan_time": (("time",), np.full(nt, np.datetime64("NaT"), dtype="datetime64[ns]")),
            "present": (("time",), np.zeros(nt, dtype=bool)),
        },
        coords={
            "time": times.values,
            "channel": np.array(channels, dtype=object),  # variable-length strings (Zarr v3 spec)
            "y": y[:, 0],
            "x": x[0, :],
            "lat": (("y", "x"), lats.astype(np.float32)),
            "lon": (("y", "x"), lons.astype(np.float32)),
        },
        attrs={
            "title": "Bora data cube: Meteosat SEVIRI + Cloud Mask on the study-area grid",
            "area_id": area.area_id,
            "crs_wkt": area.crs.to_wkt(),
            "resolution_m": float(area.pixel_size_x),
            "source": "EUMETSAT Data Store: EO:EUM:DAT:MSG:HRSEVIRI, EO:EUM:DAT:MSG:CLM",
            "license_note": "Derived from EUMETSAT licensed data: do not redistribute.",
        },
    )
    ds["seviri"].attrs = {"long_name": "SEVIRI L1.5 calibrated", "units": "% (VIS/IR_016), K"}
    ds["cloud_mask"].attrs = {
        "flag_values": [0, 1, 2, 3],
        "flag_meanings": "clear_water clear_land cloudy no_data",
        "_note": f"{CLM_FILL} = not written",
    }
    ds["solar_zenith"].attrs = {"units": "degree", "long_name": "solar zenith angle"}
    # One chunk per timestep for every time-dependent variable, so parallel workers writing
    # different timesteps never touch the same file.
    encoding = {
        "cloud_mask": {"_FillValue": CLM_FILL, "fill_value": CLM_FILL},  # unwritten -> NaN
        "scan_time": {"chunks": (1,), "units": "milliseconds since 1970-01-01", "dtype": "int64"},
        "present": {"chunks": (1,)},
    }
    # Big variables come from dask arrays, so this writes metadata and coordinates only
    ds.to_zarr(path, mode="w", compute=False, consolidated=False, encoding=encoding)
    # Small 1-D variables are written eagerly so that the cube is valid right away
    ds[["scan_time", "present"]].to_zarr(path, mode="r+", consolidated=False)


def time_index(path: Path, t: np.datetime64 | str) -> int:
    times = xr.open_zarr(path, consolidated=False)["time"].values
    idx = np.where(times == np.datetime64(pd.Timestamp(t).to_datetime64()))[0]
    if idx.size != 1:
        raise KeyError(f"{t} is not a slot of the cube")
    return int(idx[0])


def write_timestep(
    path: Path,
    t: np.datetime64 | str,
    seviri: xr.DataArray,
    clm: xr.DataArray | None,
    lat: np.ndarray,
    lon: np.ndarray,
) -> int:
    """Write one timestep into its slot. Returns the time index."""
    i = time_index(path, t)
    scan_time = np.datetime64(seviri.attrs["area_scan_time"])
    sza = astronomy.sun_zenith_angle(pd.Timestamp(scan_time).to_pydatetime(), lon, lat)
    ny, nx = lat.shape
    cm = clm.values if clm is not None else np.full((ny, nx), CLM_FILL, np.uint8)
    ds = xr.Dataset(
        {
            "seviri": (("time", "channel", "y", "x"), seviri.values[np.newaxis].astype(np.float32)),
            "cloud_mask": (("time", "y", "x"), cm[np.newaxis].astype(np.uint8)),
            "solar_zenith": (("time", "y", "x"), np.asarray(sza, np.float32)[np.newaxis]),
            "scan_time": (("time",), np.array([scan_time], dtype="datetime64[ns]")),
            "present": (("time",), np.array([True])),
        }
    )
    ds.to_zarr(path, region={"time": slice(i, i + 1)}, consolidated=False)
    return i


def open_cube(path: Path) -> xr.Dataset:
    """Open the cube lazily (nothing is read until values are needed)."""
    return xr.open_zarr(path, consolidated=False)


def load_timestep(path: Path, t: np.datetime64 | str) -> tuple[xr.DataArray, xr.DataArray]:
    """One timestep as (seviri, cloud_mask), with the attributes the quicklook plots expect.

    ``seviri`` is (channel, y, x); ``cloud_mask`` is (y, x) as float with NaN where unwritten.
    """
    ds = open_cube(path)
    i = time_index(path, t)
    step = ds.isel(time=i).load()
    if not bool(step["present"]):
        raise KeyError(f"{t} has not been written to the cube yet")
    stamp = pd.Timestamp(step["scan_time"].values).strftime("%Y-%m-%d %H:%M:%S")
    seviri = step["seviri"].assign_attrs(start_time=stamp, slot=str(step["time"].values))
    clm = step["cloud_mask"].assign_attrs(time=stamp)
    return seviri, clm


def summary(path: Path) -> dict:
    """Facts used by ``bora-cube-summary`` and the README."""
    ds = xr.open_zarr(path, consolidated=False)
    present = ds["present"].values
    n_present = int(present.sum())
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    out = {
        "timesteps_expected": int(ds.sizes["time"]),
        "timesteps_present": n_present,
        "grid (y, x)": (int(ds.sizes["y"]), int(ds.sizes["x"])),
        "channels": [str(c) for c in ds["channel"].values],
        "size_on_disk_mb": round(size / 1e6, 1),
    }
    if n_present:
        idx = np.where(present)[0]
        # lazy (dask) reductions: the cube is read chunk by chunk, never all in memory
        sev = ds["seviri"].isel(time=idx)
        cm = ds["cloud_mask"].isel(time=idx)
        out["missing_seviri_pct"] = round(float(sev.isnull().mean().compute()) * 100, 3)
        out["clm_no_data_pct"] = round(float((cm.isnull() | (cm == 3)).mean().compute()) * 100, 3)
        out["cloudy_pct"] = round(float((cm == 2).mean().compute()) * 100, 1)
        out["first_last_present"] = (
            str(ds["time"].values[idx[0]]),
            str(ds["time"].values[idx[-1]]),
        )
    return out


def main(argv: list[str] | None = None) -> None:
    """``bora-cube-summary``: print what the data cube contains."""
    import argparse

    from bora.config import load_data_config

    parser = argparse.ArgumentParser(description="Print a summary of the Bora data cube.")
    parser.add_argument("--cube", type=Path, help="default: cube_path from configs/data.yaml")
    args = parser.parse_args(argv)
    path = args.cube or load_data_config().cube_path
    if not Path(path).exists():
        raise SystemExit(f"no cube at {path}")
    for key, value in summary(path).items():
        print(f"{key:>22}: {value}")


if __name__ == "__main__":
    main()
