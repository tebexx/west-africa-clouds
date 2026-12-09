"""Error maps: where a cloud-segmentation model agrees or disagrees with the Cloud Mask.

Each pixel gets one of four colours: cloud found, clear correct, false alarm (called cloudy but
clear) and missed cloud (called clear but cloudy). One row per slot, one column per model, so
models can be compared on exactly the same scenes.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from pyresample import AreaDefinition

from bora.datasets.seg import CLOUDY_CLASS
from bora.evaluate.metrics import Confusion
from bora.evaluate.quicklook import ATTRIBUTION, _decorate

CLEAR_OK, CLOUD_OK, FALSE_ALARM, MISSED = 0, 1, 2, 3
COLORS = {
    CLEAR_OK: ("#2b2b2b", "clear, correct"),
    CLOUD_OK: ("#e8e8e8", "cloud, found"),
    FALSE_ALARM: ("#ff8c00", "false alarm (called cloud, is clear)"),
    MISSED: ("#d61f69", "missed cloud (called clear, is cloud)"),
}

# A model for these maps: (seviri (channel, y, x), solar zenith (y, x)) -> boolean cloud mask
MaskFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def error_classes(cloud_mask: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Per-pixel error class (float, NaN where the Cloud Mask has no label)."""
    cm = np.asarray(cloud_mask)
    truth = cm == CLOUDY_CLASS
    pred = np.asarray(predicted, dtype=bool)
    out = np.select(
        [truth & pred, ~truth & ~pred, ~truth & pred],
        [CLOUD_OK, CLEAR_OK, FALSE_ALARM],
        default=MISSED,
    ).astype(np.float32)
    out[~np.isin(cm, (0, 1, 2))] = np.nan
    return out


def plot_error_maps(
    scenes: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    models: dict[str, MaskFn],
    area: AreaDefinition,
    out: Path,
    year: str = "2025",
) -> Path:
    """Grid of error maps.

    ``scenes``: ``(title, ir108, cloud_mask, seviri, sza)`` per row; the first column shows IR10.8,
    then one column per model in ``models``.
    """
    crs = area.to_cartopy_crs()
    ext = crs.bounds
    ncol = 1 + len(models)
    fig, axes = plt.subplots(
        len(scenes),
        ncol,
        figsize=(6.6 * ncol, 3.9 * len(scenes) + 0.8),
        subplot_kw={"projection": crs},
        squeeze=False,
    )
    cmap = ListedColormap([COLORS[k][0] for k in sorted(COLORS)])
    norm = BoundaryNorm(np.arange(-0.5, 4.5, 1), cmap.N)
    for row, (title, ir108, cm, seviri, sza) in zip(axes, scenes, strict=True):
        row[0].imshow(
            ir108, transform=crs, extent=ext, origin="upper", cmap="gray_r", vmin=200, vmax=305
        )
        row[0].set_title(f"IR10.8  {title}")
        ok = np.isin(cm, (0, 1, 2))
        for ax, (name, fn) in zip(row[1:], models.items(), strict=True):
            pred = fn(seviri, sza)
            ax.imshow(
                error_classes(cm, pred),
                transform=crs,
                extent=ext,
                origin="upper",
                cmap=cmap,
                norm=norm,
            )
            s = Confusion.from_arrays(cm[ok] == CLOUDY_CLASS, pred[ok]).scores()
            fa = np.mean(~(cm[ok] == CLOUDY_CLASS) & pred[ok]) * 100
            mi = np.mean((cm[ok] == CLOUDY_CLASS) & ~pred[ok]) * 100
            ax.set_title(f"{name}   IoU {s['iou']:.2f} | false alarms {fa:.1f}% | missed {mi:.1f}%")
        for ax in row:
            _decorate(ax, crs)
    fig.legend(
        handles=[Patch(color=c, label=lab) for c, lab in (COLORS[k] for k in sorted(COLORS))],
        loc="lower center",
        ncol=4,
        fontsize=12,
        frameon=False,
    )
    fig.text(0.99, 0.005, ATTRIBUTION.format(year=year), ha="right", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return out
