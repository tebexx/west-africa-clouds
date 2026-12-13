"""``bora-seg-errors``: where and when the Task A models disagree with the Cloud Mask.

Scores every model on every test slot separately (not only pooled), then:

- ``per_slot.csv`` (``outputs_dir/error_analysis``): one row per slot and model with the confusion
  counts, IoU, false-alarm and missed rates, cloud cover and mean solar zenith angle;
- ``task_a_error_frequency.png``: for each model, how often each pixel is a false alarm / a missed
  cloud over the test days (fixed geographic problems show up as hot spots);
- ``task_a_error_by_hour.png``: error of each model by hour of the day (diurnal cycle);
- ``task_a_worst_slots.png``: the slots where the best model disagrees most, for all models.

Rates are shares of the labelled pixels of the slot (false alarm: called cloudy, clear in the CLM).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bora.config import load_area_config, load_data_config, load_seg_config
from bora.datasets.seg import CLOUDY_CLASS, split_time_indices
from bora.evaluate.error_maps import MaskFn, plot_error_maps
from bora.evaluate.quicklook import ATTRIBUTION, _decorate
from bora.evaluate.task_a_figures import TEXT, _style, load_mask_functions
from bora.preprocess.cube import open_cube
from bora.preprocess.grid import build_area

log = logging.getLogger(__name__)

# model display names (as returned by load_mask_functions) -> colour, matching the other figures
COLOR_BY_PREFIX = {"Threshold": "#f47230", "Gradient": "#00b894", "U-Net": "#257de0"}


def _color(name: str) -> str:
    return next(c for p, c in COLOR_BY_PREFIX.items() if name.startswith(p))


@dataclass
class ErrorAccumulator:
    """Per-slot scores and per-pixel error counts for one model."""

    shape: tuple[int, int]
    rows: list[dict] = field(default_factory=list)
    false_alarms: np.ndarray = None  # (y, x) count of slots with a false alarm
    missed: np.ndarray = None

    def __post_init__(self) -> None:
        self.false_alarms = np.zeros(self.shape, np.int32)
        self.missed = np.zeros(self.shape, np.int32)

    def add(self, time, cloud_mask: np.ndarray, pred: np.ndarray, sza: np.ndarray) -> None:
        ok = np.isin(cloud_mask, (0, 1, 2))
        truth = cloud_mask == CLOUDY_CLASS
        fa = ok & ~truth & pred
        mi = ok & truth & ~pred
        self.false_alarms += fa
        self.missed += mi
        tp = int((ok & truth & pred).sum())
        n = int(ok.sum())
        n_fa, n_mi = int(fa.sum()), int(mi.sum())
        union = tp + n_fa + n_mi
        self.rows.append(
            {
                "time": pd.Timestamp(time),
                "labelled": n,
                "cloudy_share": float(truth[ok].mean()) if n else np.nan,
                "sza_mean": float(np.nanmean(sza)),
                "tp": tp,
                "false_alarms": n_fa,
                "missed": n_mi,
                "iou": tp / union if union else np.nan,
                "false_alarm_rate": n_fa / n if n else np.nan,
                "missed_rate": n_mi / n if n else np.nan,
            }
        )


def analyse(
    ds, time_idx: np.ndarray, models: dict[str, MaskFn], slots_per_read: int = 24
) -> tuple[pd.DataFrame, dict[str, ErrorAccumulator], np.ndarray, np.ndarray]:
    """Run every model on every slot: (per-slot table, accumulators, labelled count, land share).

    ``land share``: per pixel, share of its *clear* labels that are "clear land" (CLM class 1);
    > 0.5 means land. Cloudy labels say nothing about the surface, hence clear slots only.
    """
    shape = ds.cloud_mask.shape[1:]
    acc = {name: ErrorAccumulator(shape) for name in models}
    labelled = np.zeros(shape, np.int32)
    clear_land = np.zeros(shape, np.int32)
    clear_any = np.zeros(shape, np.int32)
    for start in range(0, len(time_idx), slots_per_read):
        idx = time_idx[start : start + slots_per_read]
        raw = ds[["seviri", "cloud_mask", "solar_zenith", "time"]].isel(time=idx).load()
        for k in range(len(idx)):
            sev = raw.seviri.values[k]
            cm = raw.cloud_mask.values[k]
            sza = raw.solar_zenith.values[k]
            labelled += np.isin(cm, (0, 1, 2))
            clear_land += cm == 1
            clear_any += np.isin(cm, (0, 1))
            for name, fn in models.items():
                acc[name].add(raw.time.values[k], cm, np.asarray(fn(sev, sza), bool), sza)
        log.info("scored %d / %d slots", min(start + slots_per_read, len(time_idx)), len(time_idx))
    table = pd.concat(
        [pd.DataFrame(a.rows).assign(model=name) for name, a in acc.items()], ignore_index=True
    )
    land_share = np.where(clear_any > 0, clear_land / np.maximum(clear_any, 1), np.nan)
    return table, acc, labelled, land_share


def pick_worst(
    table: pd.DataFrame, model: str, n: int = 3, min_gap_hours: float = 6
) -> list[pd.Timestamp]:
    """The ``n`` slots with the lowest IoU for ``model``, at least ``min_gap_hours`` apart.

    The spacing avoids showing the same event three times (neighbouring slots are near-copies).
    """
    rows = table[table.model == model].sort_values("iou")
    picked: list[pd.Timestamp] = []
    for t in rows.time:
        if all(abs(t - p) >= pd.Timedelta(hours=min_gap_hours) for p in picked):
            picked.append(t)
        if len(picked) == n:
            break
    return picked


def plot_error_frequency(
    acc: dict[str, ErrorAccumulator], labelled: np.ndarray, area, out: Path
) -> Path:
    crs = area.to_cartopy_crs()
    names = list(acc)
    fig, axes = plt.subplots(
        2, len(names), figsize=(5.6 * len(names), 6.4), subplot_kw={"projection": crs},
        squeeze=False,
    )  # fmt: skip
    denom = np.where(labelled > 0, labelled, np.nan)
    for col, name in enumerate(names):
        for row, (what, counts, cmap) in enumerate(
            (
                ("false alarms", acc[name].false_alarms, "Oranges"),
                ("missed clouds", acc[name].missed, "RdPu"),
            )
        ):
            ax = axes[row, col]
            im = ax.imshow(
                counts / denom * 100, transform=crs, extent=crs.bounds, origin="upper",
                cmap=cmap, vmin=0, vmax=25,
            )  # fmt: skip
            ax.set_title(f"{name}: {what}", fontsize=10)
            _decorate(ax, crs)
        fig.colorbar(im, ax=axes[:, col], shrink=0.7, label="% of test slots", extend="max")
    fig.suptitle("How often each pixel is wrong over the test days (8-10 Aug 2025)", color=TEXT)
    fig.text(0.99, 0.005, ATTRIBUTION.format(year="2025"), ha="right", fontsize=7, color="gray")
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_error_by_hour(table: pd.DataFrame, out: Path) -> Path:
    t = table.assign(hour=table.time.dt.hour + table.time.dt.minute / 60)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8), sharex=True)
    for name, g in t.groupby("model", sort=False):
        by = g.groupby("hour")
        c = _color(name)
        a1.plot(by.iou.mean().index, (1 - by.iou.mean()) * 100, color=c, lw=2, label=name)
        a2.plot(by.false_alarm_rate.mean().index, by.false_alarm_rate.mean() * 100, color=c, lw=2)
        a2.plot(by.missed_rate.mean().index, by.missed_rate.mean() * 100, color=c, lw=1.2, ls=":")
    a1.set_ylabel("error = 1 - IoU (%)")
    a2.set_ylabel("% of labelled pixels")
    a2.plot([], [], color="#666666", lw=2, label="false alarms")
    a2.plot([], [], color="#666666", lw=1.2, ls=":", label="missed clouds")
    for a in (a1, a2):
        a.set_xlabel("hour (UTC; local solar time is ~1 h earlier)")
        a.set_xticks(range(0, 25, 3))
        # night: sun below the horizon on the test days (roughly 19:30-06:45 UTC on this coast)
        a.axvspan(0, 6.75, color="#f0f0f0", zorder=0)
        a.axvspan(19.5, 24, color="#f0f0f0", zorder=0)
        a.legend(frameon=False, fontsize=8)
        _style(a)
    a1.set_title("Error by time of day, mean over the 3 test days (grey: night)", fontsize=10)
    a2.set_title("Which kind of error", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--worst", type=int, default=3, help="how many worst slots to map")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data, seg = load_data_config(), load_seg_config()
    ds = open_cube(data.cube_path)
    channels = [str(c) for c in ds.channel.values]
    models = load_mask_functions(seg, channels)
    test_idx = split_time_indices(ds.time.values, seg.split)["test"]

    table, acc, labelled, land = analyse(ds, test_idx, models)
    out_dir = seg.outputs_dir / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "per_slot.csv", index=False)
    np.save(out_dir / "land_share.npy", land)

    area = build_area(load_area_config())
    figs = seg.figures_dir
    written = [
        plot_error_frequency(acc, labelled, area, figs / "task_a_error_frequency.png"),
        plot_error_by_hour(table, figs / "task_a_error_by_hour.png"),
    ]
    best = "U-Net"
    worst = pick_worst(table, best, args.worst)
    ir = channels.index("IR_108")
    scenes = []
    for t in worst:
        k = int(np.flatnonzero(ds.time.values == np.datetime64(t))[0])
        s = ds.isel(time=k).load()
        sev = s.seviri.values
        title = f"{str(s.scan_time.values)[:16].replace('T', ' ')} UTC"
        scenes.append((title, sev[ir], s.cloud_mask.values, sev, s.solar_zenith.values))
    written.append(plot_error_maps(scenes, models, area, figs / "task_a_worst_slots.png"))

    # summary lines for the console
    land_px = land > 0.5
    for name, a in acc.items():
        fa = a.false_alarms / np.maximum(labelled, 1)
        log.info(
            "%-20s false alarms: land %.1f %%  sea %.1f %% of slots",
            name,
            np.nanmean(fa[land_px]) * 100,
            np.nanmean(fa[~land_px & ~np.isnan(land)]) * 100,
        )
    print(table[table.model == best].nsmallest(8, "iou").to_string(index=False))
    print("worst slots mapped:", [str(t) for t in worst])
    for w in written:
        print(w)


if __name__ == "__main__":
    main()
