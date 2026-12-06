"""Data cube round-trip on synthetic data: runs everywhere, no downloaded files needed."""

import numpy as np
import pytest

pytest.importorskip("pyresample")
pytest.importorskip("zarr")

import xarray as xr

from bora.config import AreaConfig, Period
from bora.preprocess.cube import (
    create_cube,
    expected_times,
    load_timestep,
    summary,
    write_timestep,
)
from bora.preprocess.grid import build_area

CHANNELS = ["IR_108", "WV_062"]


@pytest.fixture
def small_area():
    cfg = AreaConfig(
        area_id="tiny",
        bbox=(-16.0, 13.0, -15.0, 14.0),
        crs="+proj=laea +lat_0=13.5 +lon_0=-15.5 +ellps=WGS84 +units=m",
        resolution_m=20000,
    )
    return build_area(cfg)


def test_expected_times_spans_periods():
    periods = [
        Period(name="a", start="2025-08-04T00:00", end="2025-08-04T01:00"),
        Period(name="b", start="2025-09-01T00:00", end="2025-09-01T00:30"),
    ]
    times = expected_times(periods)
    assert len(times) == 4 + 2
    assert times[0].isoformat() == "2025-08-04T00:00:00"
    assert times[-1].isoformat() == "2025-09-01T00:15:00"


def test_cube_roundtrip(tmp_path, small_area):
    times = expected_times([Period(name="a", start="2025-08-04T00:00", end="2025-08-04T01:00")])
    path = tmp_path / "cube.zarr"
    create_cube(path, small_area, CHANNELS, times)
    assert summary(path)["timesteps_present"] == 0

    ny, nx = small_area.shape
    sev = xr.DataArray(
        np.full((2, ny, nx), 250.0, np.float32),
        dims=("channel", "y", "x"),
        attrs={"area_scan_time": "2025-08-04T00:23:00"},
    )
    clm = xr.DataArray(np.full((ny, nx), 2, np.uint8), dims=("y", "x"))
    lons, lats = small_area.get_lonlats()
    i = write_timestep(path, "2025-08-04T00:15:00", sev, clm, lats, lons)
    assert i == 1

    ds = xr.open_zarr(path, consolidated=False)
    assert bool(ds["present"][1]) and not bool(ds["present"][0])
    assert np.all(ds["seviri"].isel(time=1).values == 250.0)
    assert np.all(ds["cloud_mask"].isel(time=1).values == 2)
    assert np.isnan(ds["cloud_mask"].isel(time=0).values).all()  # unwritten slot reads as missing
    assert str(ds["scan_time"].values[1]).startswith("2025-08-04T00:23")
    assert (ds["solar_zenith"].isel(time=1).values > 90).all()  # night over Senegal at 00:23 UTC
    assert summary(path)["cloudy_pct"] == 100.0

    seviri, cm = load_timestep(path, "2025-08-04T00:15")
    assert seviri.dims == ("channel", "y", "x") and cm.dims == ("y", "x")
    assert seviri.attrs["start_time"] == "2025-08-04 00:23:00"
    assert np.all(cm.values == 2)
    with pytest.raises(KeyError):
        load_timestep(path, "2025-08-04T00:00")  # slot exists but was never written

    with pytest.raises(KeyError):
        write_timestep(path, "2025-08-04T03:00:00", sev, clm, lats, lons)
