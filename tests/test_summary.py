"""Seed aggregation of the Task A summary table."""

import json

import pytest

from bora.evaluate.summary import aggregate, collect, markdown_table

GROUPS = ("all", "day", "twilight", "night")


def _payload(iou):
    res = {g: {"iou": iou, "cloudy_share": 0.8} for g in GROUPS}
    return {"results": {"test": res, "val": res}}


def test_collect_and_aggregate(tmp_path):
    (tmp_path / "threshold_ir108").mkdir()
    (tmp_path / "threshold_ir108" / "metrics.json").write_text(json.dumps(_payload(0.90)))
    for seed, iou in ((1, 0.94), (2, 0.95), (3, 0.96)):
        d = tmp_path / "unet" / f"seed_{seed}"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps(_payload(iou)))
    runs = collect(tmp_path)
    assert len(runs["threshold_ir108"]) == 1 and len(runs["unet"]) == 3
    agg = aggregate(runs, "test")
    assert agg["unet"]["all"]["mean"] == pytest.approx(0.95)
    assert agg["unet"]["all"]["std"] == pytest.approx(0.01)  # sample std of 0.94, 0.95, 0.96
    assert agg["threshold_ir108"]["all"]["std"] == 0.0
    assert agg["always_cloudy"]["all"]["mean"] == 0.8
    md = markdown_table(agg, "t")
    assert "0.950 ± 0.010" in md and "| U-Net | 3 |" in md
