"""``bora-seg-figures``: the Task A figures shown in the README.

Run after ``bora-seg-train-all``. Writes to ``figures_dir`` (``configs/seg.yaml``, committed):

- ``task_a_split.png``: cloud cover of every slot, coloured by train / validation / test / gap;
- ``task_a_results.png``: error (1 - IoU) per model and illumination, mean and spread over seeds;
- ``task_a_lr_schedule.png``: U-Net validation loss, constant vs cosine learning rate
  (only if the constant-rate run was kept in ``outputs_dir/first_runs_constant_lr``);
- ``task_a_error_maps.png``: where each model disagrees with the Cloud Mask on test slots.

Learned models are loaded from the run with the default ``seed`` of the config.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bora.config import SegConfig, load_area_config, load_data_config, load_seg_config
from bora.datasets.seg import CLOUDY_CLASS, build_features, split_time_indices
from bora.evaluate.error_maps import MaskFn, plot_error_maps
from bora.evaluate.quicklook import ATTRIBUTION
from bora.evaluate.summary import GROUPS, MODELS
from bora.preprocess.cube import open_cube, time_index
from bora.preprocess.grid import build_area

log = logging.getLogger(__name__)

# Categorical slots validated for colour-blind separation (dataviz reference palette);
# each entity keeps its colour in every figure.
MODEL_COLORS = {"threshold_ir108": "#f47230", "gbm_pixel": "#00b894", "unet": "#257de0"}
SPLIT_COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894", "gap": "#9c9c9c"}
SPLIT_LABELS = {
    "train": "train",
    "val": "validation",
    "test": "test",
    "gap": "gap day (unused)",
}
TEXT, GRID = "#191919", "#e5e5e5"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _attribute(fig, year: str = "2025") -> None:
    fig.text(0.99, 0.005, ATTRIBUTION.format(year=year), ha="right", va="bottom", fontsize=7,
             color="#666666")  # fmt: skip


# --------------------------------------------------------------------------- split timeline
def cloud_cover_per_slot(ds) -> pd.Series:
    """Cloudy share of labelled pixels in every slot (lazy over the whole cube)."""
    cm = ds.cloud_mask
    labelled = cm.isin([0, 1, 2]).sum(("y", "x"))
    cloudy = (cm == CLOUDY_CLASS).sum(("y", "x"))
    share = (cloudy / labelled).compute()
    return pd.Series(share.values, index=pd.DatetimeIndex(ds.time.values))


def plot_split_timeline(cover: pd.Series, seg: SegConfig, out: Path) -> Path:
    idx = split_time_indices(cover.index.values, seg.split)
    which = np.full(len(cover), "gap", dtype=object)
    for name, i in idx.items():
        which[i] = name
    # one panel per contiguous period (the two weeks are three weeks apart)
    breaks = np.flatnonzero(np.diff(cover.index.values) > np.timedelta64(1, "D")) + 1
    periods = np.split(np.arange(len(cover)), breaks)
    widths = [len(p) for p in periods]
    fig, axes = plt.subplots(
        1, len(periods), figsize=(12, 3.4), sharey=True, gridspec_kw={"width_ratios": widths}
    )
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, periods, strict=True):
        t, v, w = cover.index[p], cover.values[p] * 100, which[p]
        ax.plot(t, v, color="#bbbbbb", lw=0.8, zorder=1)
        for name, color in SPLIT_COLORS.items():
            m = w == name
            if m.any():
                ax.scatter(t[m], v[m], s=6, color=color, zorder=2, lw=0)
        # name each block of days once, above the curve
        for name in SPLIT_COLORS:
            m = w == name
            if not m.any():
                continue
            days = pd.DatetimeIndex(t[m]).normalize().unique()
            groups = np.split(days, np.flatnonzero(np.diff(days) > pd.Timedelta("1D")) + 1)
            for g in groups:
                mid = g[0] + (g[-1] - g[0]) / 2 + pd.Timedelta("12h")
                ax.text(mid, 104, SPLIT_LABELS[name].split(" (")[0], ha="center", va="bottom",
                        fontsize=8, color=TEXT)  # fmt: skip
        ax.set_ylim(0, 112)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(matplotlib.dates.DayLocator())
        ax.tick_params(axis="x", labelsize=8)
        _style(ax)
    axes[0].set_ylabel("cloudy pixels (%)")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=SPLIT_LABELS[n])
        for n, c in SPLIT_COLORS.items()
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    fig.suptitle(
        "Temporal split by whole days: Cloud Mask cloud cover of every 15-min slot",
        y=0.9, fontsize=10, color=TEXT,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.02, 1, 0.86))
    _attribute(fig)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- results bars
def plot_results(summary: dict, out: Path, split: str = "test") -> Path:
    agg = summary[split]
    models = [m for m in MODELS if m in agg]
    x = np.arange(len(GROUPS))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for k, m in enumerate(models):
        err = np.array([1 - agg[m][g]["mean"] for g in GROUPS]) * 100
        sd = np.array([agg[m][g]["std"] for g in GROUPS]) * 100
        n = agg[m]["all"]["n"]
        pos = x - 0.4 + width * (k + 0.5)
        label = MODELS[m] + (f" (mean ± sd, {n} seeds)" if n > 1 else "")
        ax.bar(pos, err, width * 0.92, color=MODEL_COLORS[m], label=label, yerr=sd,
               error_kw={"elinewidth": 1, "capsize": 2, "ecolor": TEXT})  # fmt: skip
        for xi, e in zip(pos, err, strict=True):
            ax.text(xi, e + 0.4, f"{e:.1f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ref = np.array([1 - agg["always_cloudy"][g]["mean"] for g in GROUPS]) * 100
    for xi, r in zip(x, ref, strict=True):
        ax.hlines(r, xi - 0.42, xi + 0.42, colors="#666666", linestyles="--", lw=1)
    ax.plot([], [], color="#666666", ls="--", lw=1, label='"always cloudy" (reference)')
    ax.set_xticks(x, GROUPS)
    ax.set_ylabel("error = 1 - IoU of the cloudy class (%)")
    ax.set_title(
        f"Task A on the {'test days (8-10 Aug 2025)' if split == 'test' else 'validation day'}"
        ": lower is better",
        fontsize=10, color=TEXT,
    )  # fmt: skip
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_ylim(0, max(ref.max(), 1) * 1.1)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- learning rate
def plot_lr_schedule(constant: dict, cosine: dict, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for hist, name, color in (
        (constant, "constant learning rate", "#f47230"),
        (cosine, "cosine learning-rate decay", "#257de0"),
    ):
        ep = np.arange(len(hist["val_loss"]))
        ax.plot(ep, hist["val_loss"], color=color, lw=2, label=name)
        b = hist["best_epoch"]
        ax.plot(b, hist["val_loss"][b], "o", ms=8, color=color, mec="white", mew=2)
    ax.plot([], [], "o", color="#666666", mec="white", label="epoch kept (lowest validation loss)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss (BCE)")
    ax.set_title("U-Net, seed 42: the decaying step lets the weights settle", fontsize=10,
                 color=TEXT)  # fmt: skip
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- error maps
def load_mask_functions(seg: SegConfig, channels: list[str]) -> dict[str, MaskFn]:
    """Every trained model as ``(seviri, sza) -> bool mask``, at its validation cut-off."""
    import joblib
    import torch

    from bora.datasets.patches import Normalizer
    from bora.models.gbm import predict_proba_image
    from bora.models.unet import UNet, predict_proba

    d, seed = seg.outputs_dir, seg.seed
    feats = (seg.features.channels, seg.features.extra)

    def features(sev, sza):
        return build_features(sev, channels, sza, *feats)

    out: dict[str, MaskFn] = {}
    thr = json.loads((d / "threshold_ir108" / "metrics.json").read_text())
    ir = channels.index("IR_108")
    out[f"Threshold {thr['threshold_k']:.0f} K"] = lambda sev, sza: sev[ir] < thr["threshold_k"]

    gdir = d / "gbm_pixel" / f"seed_{seed}"
    gbm, gcut = joblib.load(gdir / "model.joblib"), json.loads((gdir / "metrics.json").read_text())
    out["Gradient boosting"] = lambda sev, sza: (
        predict_proba_image(gbm, features(sev, sza)) >= gcut["cutoff"]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(d / "unet" / f"seed_{seed}" / "model.pt", map_location=device,
                    weights_only=False)  # fmt: skip
    net = UNet(ck["in_channels"], ck["config"]["base_channels"], ck["config"]["depth"])
    net.load_state_dict(ck["state_dict"])
    net.to(device)
    norm = Normalizer.from_dict(ck["normalizer"])

    def unet_mask(sev, sza):
        x = torch.from_numpy(norm.apply(features(sev, sza))[None])
        return predict_proba(net, x).numpy()[0] >= ck["cutoff"]

    out["U-Net"] = unet_mask
    return out


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data, seg = load_data_config(), load_seg_config()
    figs = seg.figures_dir
    figs.mkdir(parents=True, exist_ok=True)
    ds = open_cube(data.cube_path)
    written = [plot_split_timeline(cloud_cover_per_slot(ds), seg, figs / "task_a_split.png")]

    summary_file = seg.outputs_dir / "summary.json"
    if not summary_file.exists():
        raise SystemExit("summary.json missing: run bora-seg-summary (or bora-seg-train-all) first")
    written.append(plot_results(json.loads(summary_file.read_text()), figs / "task_a_results.png"))

    first = seg.outputs_dir / "first_runs_constant_lr" / "unet" / "metrics.json"
    cos = seg.outputs_dir / "unet" / f"seed_{seg.seed}" / "metrics.json"
    if first.exists() and cos.exists():
        h0, h1 = (json.loads(f.read_text())["history"] for f in (first, cos))
        written.append(plot_lr_schedule(h0, h1, figs / "task_a_lr_schedule.png"))

    channels = [str(c) for c in ds.channel.values]
    models = load_mask_functions(seg, channels)
    ir = channels.index("IR_108")
    scenes = []
    for t in seg.error_map_slots:
        s = ds.isel(time=time_index(data.cube_path, t)).load()
        sev = s.seviri.values
        title = f"{str(s.scan_time.values)[:16].replace('T', ' ')} UTC"
        scenes.append((title, sev[ir], s.cloud_mask.values, sev, s.solar_zenith.values))
    area = build_area(load_area_config())
    written.append(plot_error_maps(scenes, models, area, figs / "task_a_error_maps.png"))
    for w in written:
        print(w)


if __name__ == "__main__":
    main()
