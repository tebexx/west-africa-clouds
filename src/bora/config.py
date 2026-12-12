"""Typed configuration loaded from ``configs/*.yaml``.

Every script takes its parameters from these models: no hardcoded paths or IDs elsewhere.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


class Period(BaseModel):
    name: str
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def _check_order(self) -> Period:
        if self.end <= self.start:
            raise ValueError(f"period '{self.name}': end must be after start")
        return self


class CollectionConfig(BaseModel):
    id: str
    entry_glob: str | None = None
    sample_minutes: int = Field(15, gt=0)


class DownloadConfig(BaseModel):
    max_retries: int = Field(5, ge=1)
    backoff_seconds: float = Field(10, ge=0)
    keep_raw: bool = False
    workers: int = Field(3, ge=1)


class DataConfig(BaseModel):
    raw_dir: Path
    cube_path: Path
    periods: list[Period]
    collections: dict[str, CollectionConfig]
    channels: list[str]
    download: DownloadConfig = DownloadConfig()

    @field_validator("raw_dir", "cube_path")
    @classmethod
    def _resolve(cls, v: Path) -> Path:
        return v if v.is_absolute() else PROJECT_ROOT / v


class ResamplingConfig(BaseModel):
    method: str = "nearest"
    radius_of_influence_m: float = Field(6000, gt=0)


class AreaConfig(BaseModel):
    area_id: str
    description: str = ""
    bbox: tuple[float, float, float, float]
    crs: str
    resolution_m: float = Field(gt=0)
    resampling: ResamplingConfig = ResamplingConfig()

    @field_validator("bbox")
    @classmethod
    def _check_bbox(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        lon_min, lat_min, lon_max, lat_max = v
        if not (-180 <= lon_min < lon_max <= 180 and -90 <= lat_min < lat_max <= 90):
            raise ValueError(f"invalid bbox {v}")
        return v


class SplitConfig(BaseModel):
    """Days (UTC dates) of each split. Days not listed anywhere are left out (gap days)."""

    train_days: list[date]
    val_days: list[date]
    test_days: list[date]

    @model_validator(mode="after")
    def _check_disjoint(self) -> SplitConfig:
        sets = [set(self.train_days), set(self.val_days), set(self.test_days)]
        if not all(sets):
            raise ValueError("every split needs at least one day")
        if (sets[0] & sets[1]) or (sets[0] & sets[2]) or (sets[1] & sets[2]):
            raise ValueError("a day cannot belong to two splits")
        return self


class FeaturesConfig(BaseModel):
    channels: list[str]
    extra: list[str] = []


class DayNightConfig(BaseModel):
    day_max_sza: float = Field(80.0, gt=0, le=90)
    night_min_sza: float = Field(90.0, gt=0, le=180)


def _grid(start: float, stop: float, step: float) -> list[float]:
    """Inclusive grid ``start, start + step, ..., stop`` without float drift."""
    if not (step > 0 and stop > start):
        raise ValueError(f"invalid search grid {(start, stop, step)}")
    n = round((stop - start) / step)
    return [round(start + i * step, 10) for i in range(n + 1)]


class GBMConfig(BaseModel):
    max_iter: int = Field(500, gt=0)
    learning_rate: float = Field(0.1, gt=0)
    max_leaf_nodes: int = Field(31, gt=1)
    n_iter_no_change: int = Field(10, gt=0)
    max_pixels: int = Field(2_000_000, gt=0)
    val_pixels: int = Field(1_000_000, gt=0)
    prob_search: tuple[float, float, float] = (0.05, 0.95, 0.01)
    select_by: Literal["iou", "f1", "accuracy"] = "iou"

    @field_validator("prob_search")
    @classmethod
    def _check_search(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        _grid(*v)
        if not (v[0] > 0 and v[1] < 1):
            raise ValueError("probability cut-offs must be inside (0, 1)")
        return v

    def candidates(self) -> list[float]:
        return _grid(*self.prob_search)


class ThresholdConfig(BaseModel):
    ir108_k: float = Field(gt=150, lt=350)
    search_k: tuple[float, float, float] = (230.0, 300.0, 1.0)  # start, stop (inclusive), step
    select_by: Literal["iou", "f1", "accuracy"] = "iou"

    @field_validator("search_k")
    @classmethod
    def _check_search(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        _grid(*v)
        return v

    def candidates(self) -> list[float]:
        return _grid(*self.search_k)


class BaselinesConfig(BaseModel):
    threshold: ThresholdConfig
    gbm: GBMConfig = GBMConfig()


class UNetConfig(BaseModel):
    patch_size: int = Field(64, gt=0)
    base_channels: int = Field(32, gt=0)
    depth: int = Field(3, ge=1, le=5)
    batch_size: int = Field(32, gt=0)
    epochs: int = Field(30, gt=0)
    patience: int = Field(10, gt=0)
    lr_schedule: Literal["cosine", "constant"] = "cosine"
    patches_per_epoch: int = Field(6400, gt=0)
    lr: float = Field(1e-3, gt=0)
    weight_decay: float = Field(1e-4, ge=0)
    augment: bool = True
    amp: bool = True
    norm_pixels: int = Field(500_000, gt=0)
    prob_search: tuple[float, float, float] = (0.05, 0.95, 0.01)
    select_by: Literal["iou", "f1", "accuracy"] = "iou"

    @model_validator(mode="after")
    def _check(self) -> UNetConfig:
        if self.patch_size % 2**self.depth:
            raise ValueError("patch_size must be divisible by 2**depth")
        _grid(*self.prob_search)
        return self

    def candidates(self) -> list[float]:
        return _grid(*self.prob_search)


class MlflowConfig(BaseModel):
    tracking_db: Path = Path("mlflow.db")
    artifact_dir: Path = Path("mlruns")
    experiment: str

    @field_validator("tracking_db", "artifact_dir")
    @classmethod
    def _resolve(cls, v: Path) -> Path:
        return v if v.is_absolute() else PROJECT_ROOT / v


class SegConfig(BaseModel):
    seed: int = 42
    seeds: list[int] = [42]
    split: SplitConfig
    features: FeaturesConfig
    day_night: DayNightConfig = DayNightConfig()
    baselines: BaselinesConfig
    unet: UNetConfig = UNetConfig()
    mlflow: MlflowConfig
    outputs_dir: Path = Path("outputs/task_a")
    figures_dir: Path = Path("docs/figures")  # README figures (committed; derived images only)
    error_map_slots: list[str] = []  # test slots shown side by side for every model

    @field_validator("outputs_dir", "figures_dir")
    @classmethod
    def _resolve(cls, v: Path) -> Path:
        return v if v.is_absolute() else PROJECT_ROOT / v


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data_config(path: Path | str = CONFIG_DIR / "data.yaml") -> DataConfig:
    return DataConfig.model_validate(_read_yaml(Path(path)))


def load_area_config(path: Path | str = CONFIG_DIR / "area.yaml") -> AreaConfig:
    return AreaConfig.model_validate(_read_yaml(Path(path)))


def load_seg_config(path: Path | str = CONFIG_DIR / "seg.yaml") -> SegConfig:
    return SegConfig.model_validate(_read_yaml(Path(path)))
