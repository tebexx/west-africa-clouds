"""Task A data for the U-Net: whole images of a split in memory, and random crops of them.

- :class:`Normalizer`: per-feature mean / std computed on **train** pixels only (computing them on
  all days would leak information about validation and test into training).
- :func:`load_split`: every slot of a split as normalised float16 images (train = 768 slots
  x 14 features x 188 x 366 = ~1.5 GB) plus uint8 labels (255 = no label, ignored by the loss).
- :class:`PatchDataset`: random ``patch_size`` crops from random slots, with optional flips and
  90-degree rotations (data augmentation: the same cloud seen in a different orientation is still
  a cloud, so the model should not depend on it).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import xarray as xr

from bora.config import DayNightConfig
from bora.datasets.seg import PixelSample, iter_blocks

IGNORE = 255  # label value for pixels without a Cloud Mask label


@dataclass(frozen=True)
class Normalizer:
    mean: np.ndarray  # (n_features,)
    std: np.ndarray  # (n_features,)

    @classmethod
    def fit(cls, sample: PixelSample) -> Normalizer:
        std = sample.X.std(axis=0)
        return cls(
            sample.X.mean(axis=0).astype(np.float32), np.where(std > 0, std, 1).astype(np.float32)
        )

    def apply(self, features: np.ndarray) -> np.ndarray:
        """(..., feature, y, x) -> standardised, NaN replaced by 0 (= the training mean)."""
        shape = (-1, 1, 1)
        z = (features - self.mean.reshape(shape)) / self.std.reshape(shape)
        return np.nan_to_num(z, nan=0.0).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> Normalizer:
        return cls(np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32))


@dataclass
class SplitImages:
    features: np.ndarray  # (t, feature, y, x) float16, normalised
    labels: np.ndarray  # (t, y, x) uint8: 1 cloudy, 0 clear, IGNORE no label
    illumination: np.ndarray  # (t, y, x) uint8
    time_index: np.ndarray  # (t,)


def labels_to_uint8(label: np.ndarray) -> np.ndarray:
    out = np.full(label.shape, IGNORE, dtype=np.uint8)
    ok = ~np.isnan(label)
    out[ok] = label[ok].astype(np.uint8)
    return out


def load_split(
    ds: xr.Dataset,
    time_idx: np.ndarray,
    channels: Sequence[str],
    extra: Sequence[str],
    day_night: DayNightConfig,
    norm: Normalizer,
) -> SplitImages:
    feats, labels, ill = [], [], []
    for block in iter_blocks(ds, time_idx, channels, extra, day_night):
        feats.append(norm.apply(block.features).astype(np.float16))
        labels.append(labels_to_uint8(block.label))
        ill.append(block.illumination)
    return SplitImages(
        np.concatenate(feats), np.concatenate(labels), np.concatenate(ill), np.asarray(time_idx)
    )


class PatchDataset:
    """Random crops for training (a ``torch.utils.data.Dataset`` by duck typing).

    Each index draws a fresh random slot and position, so every epoch sees different crops.
    """

    def __init__(
        self,
        images: SplitImages,
        patch_size: int,
        length: int,
        augment: bool,
        seed: int,
    ) -> None:
        _, _, ny, nx = images.features.shape
        if patch_size > min(ny, nx):
            raise ValueError("patch larger than the image")
        self.images, self.patch, self.length, self.augment = images, patch_size, length, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, _: int) -> tuple[np.ndarray, np.ndarray]:
        f, lab = self.images.features, self.images.labels
        t = self.rng.integers(f.shape[0])
        y0 = self.rng.integers(f.shape[2] - self.patch + 1)
        x0 = self.rng.integers(f.shape[3] - self.patch + 1)
        x = f[t, :, y0 : y0 + self.patch, x0 : x0 + self.patch].astype(np.float32)
        y = lab[t, y0 : y0 + self.patch, x0 : x0 + self.patch]
        if self.augment:
            k = int(self.rng.integers(4))
            x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
            if self.rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
        return np.ascontiguousarray(x), np.ascontiguousarray(y)
