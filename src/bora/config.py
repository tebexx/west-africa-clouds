"""Typed configuration loaded from ``configs/*.yaml``.

Every script takes its parameters from these models: no hardcoded paths or IDs elsewhere.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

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


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data_config(path: Path | str = CONFIG_DIR / "data.yaml") -> DataConfig:
    return DataConfig.model_validate(_read_yaml(Path(path)))


def load_area_config(path: Path | str = CONFIG_DIR / "area.yaml") -> AreaConfig:
    return AreaConfig.model_validate(_read_yaml(Path(path)))
