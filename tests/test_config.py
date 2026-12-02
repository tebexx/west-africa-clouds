import pytest
from pydantic import ValidationError

from bora.config import AreaConfig, Period, load_area_config, load_data_config


def test_repo_configs_load():
    data = load_data_config()
    area = load_area_config()
    assert {"seviri", "clm"} <= set(data.collections)
    assert data.raw_dir.is_absolute()
    assert len(data.channels) == 11
    assert area.resolution_m > 0


def test_period_order_is_validated():
    with pytest.raises(ValidationError):
        Period(name="bad", start="2023-07-02T00:00:00", end="2023-07-01T00:00:00")


def test_bbox_is_validated():
    with pytest.raises(ValidationError):
        AreaConfig(area_id="x", bbox=(16, 43, 6, 48), crs="EPSG:4326", resolution_m=3000)
