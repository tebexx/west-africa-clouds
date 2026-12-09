"""Task A data: turn the cube into (features, label) examples for cloud segmentation.

- **Split by day** (:func:`split_time_indices`): whole UTC days go to train / val / test, as listed
  in ``configs/seg.yaml``; days not listed are gap days and are never used.
- **Label** (:func:`cloud_label`): 1 = cloudy, 0 = clear (water or land), NaN = no label
  (Cloud Mask "no data" or slot never written). Pixels without a label are ignored everywhere.
- **Features** (:func:`build_features`): the SEVIRI channels plus a few extras that are standard in
  cloud detection (solar zenith angle, IR10.8 - IR12.0 for thin cirrus, IR3.9 - IR10.8 for low
  cloud and fog at night).
- **Illumination** (:func:`illumination`): day / twilight / night from the solar zenith angle,
  so that metrics can be reported separately.
- **Pixel samples** (:func:`sample_pixels`): a random subset of labelled pixels for the per-pixel
  baselines, read from the cube a few slots at a time so memory stays bounded.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import xarray as xr

from bora.config import DayNightConfig, SplitConfig

CLOUDY_CLASS = 2  # Cloud Mask classes: 0 clear water, 1 clear land, 2 cloudy, 3 no data
DAY, TWILIGHT, NIGHT = 0, 1, 2
ILLUMINATION_NAMES = {DAY: "day", TWILIGHT: "twilight", NIGHT: "night"}

# name -> (function of a channel getter and solar zenith) for the derived features
_EXTRA = {
    "solar_zenith": lambda ch, sza: sza,
    "ir108_minus_ir120": lambda ch, sza: ch("IR_108") - ch("IR_120"),
    "ir039_minus_ir108": lambda ch, sza: ch("IR_039") - ch("IR_108"),
}


def split_time_indices(times: Sequence | np.ndarray, split: SplitConfig) -> dict[str, np.ndarray]:
    """Indices of the cube time axis belonging to each split (by UTC calendar day)."""
    days = pd.DatetimeIndex(times).date
    out = {}
    for name, wanted in (
        ("train", split.train_days),
        ("val", split.val_days),
        ("test", split.test_days),
    ):
        wanted_set: set[date] = set(wanted)
        out[name] = np.flatnonzero([d in wanted_set for d in days])
    return out


def cloud_label(cloud_mask: np.ndarray) -> np.ndarray:
    """Cloud Mask classes -> 1 cloudy / 0 clear / NaN no label (float32)."""
    cm = np.asarray(cloud_mask, dtype=np.float32)
    label = np.where(cm == CLOUDY_CLASS, 1.0, 0.0).astype(np.float32)
    label[~np.isin(cm, (0, 1, 2))] = np.nan  # no data (3), unwritten (NaN / 255)
    return label


def illumination(sza: np.ndarray, cfg: DayNightConfig) -> np.ndarray:
    """0 = day, 1 = twilight, 2 = night (uint8, same shape as ``sza``)."""
    out = np.full(np.shape(sza), TWILIGHT, dtype=np.uint8)
    out[sza <= cfg.day_max_sza] = DAY
    out[sza >= cfg.night_min_sza] = NIGHT
    return out


def feature_names(channels: Sequence[str], extra: Sequence[str]) -> list[str]:
    unknown = set(extra) - set(_EXTRA)
    if unknown:
        raise ValueError(f"unknown extra features {sorted(unknown)}; known: {sorted(_EXTRA)}")
    return [*channels, *extra]


def build_features(
    seviri: np.ndarray,
    cube_channels: Sequence[str],
    sza: np.ndarray,
    channels: Sequence[str],
    extra: Sequence[str],
) -> np.ndarray:
    """Stack the feature planes.

    ``seviri`` is (..., channel, y, x) in the order of ``cube_channels``; ``sza`` is (..., y, x).
    Returns (..., feature, y, x) float32 in the order of :func:`feature_names`.
    """
    names = feature_names(channels, extra)
    pos = {c: i for i, c in enumerate(cube_channels)}

    def ch(name: str) -> np.ndarray:
        return seviri[..., pos[name], :, :]

    planes = [ch(c) for c in channels] + [_EXTRA[e](ch, sza) for e in extra]
    assert len(planes) == len(names)
    return np.stack(planes, axis=-3).astype(np.float32)


@dataclass
class PixelSample:
    """Flat per-pixel examples (rows = pixels)."""

    X: np.ndarray  # (n, n_features) float32
    y: np.ndarray  # (n,) uint8, 1 = cloudy
    illumination: np.ndarray  # (n,) uint8, see ILLUMINATION_NAMES
    time_index: np.ndarray  # (n,) int, position on the cube time axis
    feature_names: list[str]


@dataclass
class Block:
    """A few consecutive slots of one split, as image-shaped arrays."""

    time_index: np.ndarray  # (t,) positions on the cube time axis
    features: np.ndarray  # (t, feature, y, x) float32
    label: np.ndarray  # (t, y, x) float32: 1 cloudy, 0 clear, NaN no label
    illumination: np.ndarray  # (t, y, x) uint8


def iter_blocks(
    ds: xr.Dataset,
    time_idx: np.ndarray,
    channels: Sequence[str],
    extra: Sequence[str],
    day_night: DayNightConfig,
    slots_per_read: int = 48,
) -> Iterator[Block]:
    """Read the given timesteps ``slots_per_read`` at a time (~150 MB per block).

    Used both to sample training pixels and to evaluate a whole split, so memory use does not
    grow with the number of slots.
    """
    cube_channels = [str(c) for c in ds["channel"].values]
    for start in range(0, len(time_idx), slots_per_read):
        idx = np.asarray(time_idx[start : start + slots_per_read])
        raw = ds[["seviri", "cloud_mask", "solar_zenith"]].isel(time=idx).load()
        sza = raw["solar_zenith"].values
        yield Block(
            time_index=idx,
            features=build_features(raw["seviri"].values, cube_channels, sza, channels, extra),
            label=cloud_label(raw["cloud_mask"].values),
            illumination=illumination(sza, day_night),
        )


def sample_pixels(
    ds: xr.Dataset,
    time_idx: np.ndarray,
    channels: Sequence[str],
    extra: Sequence[str],
    day_night: DayNightConfig,
    max_pixels: int | None,
    seed: int,
    slots_per_read: int = 48,
) -> PixelSample:
    """Random labelled pixels from the given timesteps (the same number from each slot).

    Taking the same number from every slot keeps hours of the day, and day vs night, balanced as
    in the data. ``max_pixels=None`` keeps every labelled pixel.
    """
    rng = np.random.default_rng(seed)
    names = feature_names(channels, extra)
    per_slot = None if max_pixels is None else max(1, max_pixels // max(1, len(time_idx)))

    parts: dict[str, list[np.ndarray]] = {"X": [], "y": [], "ill": [], "t": []}
    for block in iter_blocks(ds, time_idx, channels, extra, day_night, slots_per_read):
        for k, t in enumerate(block.time_index):
            lab = block.label[k].ravel()
            ok = np.flatnonzero(~np.isnan(lab))  # pixels without a label are never used
            if per_slot is not None and ok.size > per_slot:
                ok = rng.choice(ok, per_slot, replace=False)
            parts["X"].append(block.features[k].reshape(len(names), -1)[:, ok].T)
            parts["y"].append(lab[ok].astype(np.uint8))
            parts["ill"].append(block.illumination[k].ravel()[ok])
            parts["t"].append(np.full(ok.size, t, dtype=np.int32))
    return PixelSample(
        X=np.concatenate(parts["X"]),
        y=np.concatenate(parts["y"]),
        illumination=np.concatenate(parts["ill"]),
        time_index=np.concatenate(parts["t"]),
        feature_names=names,
    )
