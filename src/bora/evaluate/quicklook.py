"""Quicklook: IR10.8 brightness temperature next to the EUMETSAT Cloud Mask, on a map.

Usage::

    bora-quicklook                      # first SEVIRI + CLM files found in data/raw
    bora-quicklook --seviri F.nat --clm G.grb --out outputs/quicklooks/x.png
    bora-quicklook --time 2025-08-10T14:00    # one timestep read from the data cube
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")  # no window needed: we only write files
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap
from pyresample import AreaDefinition

from bora.config import PROJECT_ROOT, load_area_config, load_data_config
from bora.preprocess.clm import CLASS_NAMES, CLOUDY, load_clm_on_grid
from bora.preprocess.cube import load_timestep
from bora.preprocess.grid import build_area
from bora.preprocess.seviri import load_seviri_on_grid

log = logging.getLogger(__name__)

CLM_COLORS = ["#1f4e79", "#c8a165", "#f2f2f2", "#000000"]  # water, land, cloud, no data
ATTRIBUTION = "Contains modified EUMETSAT Meteosat data {year}"


def _decorate(ax, crs) -> None:
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="#ffd400", linewidth=0.8)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"), edgecolor="#ff7f0e", linewidth=0.6)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.6)
    gl.top_labels = gl.right_labels = False


def plot_quicklook(
    seviri: xr.DataArray, clm: xr.DataArray, area: AreaDefinition, out: Path
) -> Path:
    crs = area.to_cartopy_crs()
    extent = crs.bounds
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), subplot_kw={"projection": crs})

    ir = seviri.sel(channel="IR_108").values
    im = axes[0].imshow(
        ir, transform=crs, extent=extent, origin="upper", cmap="gray_r", vmin=200, vmax=305
    )
    cb = fig.colorbar(im, ax=axes[0], shrink=0.8, label="Brightness temperature IR10.8 (K)")
    cb.ax.axhline(233, color="red", linewidth=1.5)  # deep-convection threshold
    axes[0].set_title(f"SEVIRI IR10.8  {seviri.attrs['start_time']} UTC")

    cmap = ListedColormap(CLM_COLORS)
    norm = BoundaryNorm(np.arange(-0.5, 4.5, 1), cmap.N)
    im2 = axes[1].imshow(
        clm.values, transform=crs, extent=extent, origin="upper", cmap=cmap, norm=norm
    )
    cb2 = fig.colorbar(im2, ax=axes[1], shrink=0.8, ticks=list(CLASS_NAMES))
    cb2.ax.set_yticklabels(list(CLASS_NAMES.values()))
    axes[1].set_title(f"EUMETSAT Cloud Mask  {clm.attrs['time']} UTC")

    for ax in axes:
        _decorate(ax, crs)
    year = str(seviri.attrs["start_time"])[:4]
    fig.text(0.99, 0.01, ATTRIBUTION.format(year=year), ha="right", fontsize=8, color="gray")
    fig.tight_layout()

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_cloud_overlay(
    seviri: xr.DataArray, clm: xr.DataArray, area: AreaDefinition, ax=None
) -> plt.Axes:
    """IR10.8 with the outline of the Cloud Mask "cloudy" class drawn on top.

    If the two layers are aligned, the outline follows the edges of the cold (bright) clouds.
    """
    crs = area.to_cartopy_crs()
    extent = crs.bounds
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5), subplot_kw={"projection": crs})
    ir = seviri.sel(channel="IR_108").values
    ax.imshow(ir, transform=crs, extent=extent, origin="upper", cmap="gray_r", vmin=200, vmax=305)
    cloudy = (clm.values == CLOUDY).astype(float)
    ax.contour(
        cloudy,
        levels=[0.5],
        colors="#00e5ff",
        linewidths=0.7,
        transform=crs,
        extent=extent,
        origin="upper",
    )
    _decorate(ax, crs)
    ax.set_title(f"IR10.8 + Cloud Mask 'cloudy' outline  {seviri.attrs['start_time']} UTC")
    year = str(seviri.attrs["start_time"])[:4]
    ax.text(
        0.99,
        0.01,
        ATTRIBUTION.format(year=year),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        color="white",
    )
    return ax


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seviri", type=Path)
    parser.add_argument("--clm", type=Path)
    parser.add_argument("--time", help="read this slot from the data cube, e.g. 2025-08-10T14:00")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    dcfg, acfg = load_data_config(), load_area_config()
    area = build_area(acfg)
    if args.time:
        seviri, clm = load_timestep(dcfg.cube_path, args.time)
    else:
        seviri_file = args.seviri or sorted(dcfg.raw_dir.glob("seviri/*/*.nat"))[0]
        clm_file = args.clm or sorted(dcfg.raw_dir.glob("clm/*/*.grb"))[0]
        seviri = load_seviri_on_grid(seviri_file, area, dcfg.channels, acfg.resampling)
        clm = load_clm_on_grid(clm_file, area, acfg.resampling)

    stamp = str(seviri.attrs["start_time"]).replace(" ", "T").replace(":", "")[:15]
    out = args.out or PROJECT_ROOT / "outputs" / "quicklooks" / f"quicklook_{stamp}.png"
    log.info("written: %s", plot_quicklook(seviri, clm, area, out))


if __name__ == "__main__":
    main()
