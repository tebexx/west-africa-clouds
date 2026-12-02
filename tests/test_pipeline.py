"""Planning logic of the cube-building pipeline (no network, no data)."""

from datetime import datetime

import pandas as pd

from bora.ingest.pipeline import Job, plan_jobs, select_slots, slot_of


def test_slot_of_rounds_sensing_start_to_nominal_slot():
    assert slot_of(datetime(2025, 8, 4, 0, 0, 9)) == datetime(2025, 8, 4, 0, 0)
    assert slot_of(datetime(2025, 8, 4, 0, 14, 58)) == datetime(2025, 8, 4, 0, 15)
    assert slot_of(pd.Timestamp("2025-08-04T23:59:59Z")) == datetime(2025, 8, 5, 0, 0)


def test_plan_matches_products_and_skips_done_slots():
    t = [datetime(2025, 8, 4, 0, m) for m in (0, 15, 30, 45)]
    seviri = [(datetime(2025, 8, 4, 0, m, 9), f"S{m}") for m in (0, 15, 45)]  # 00:30 missing
    clm = [(datetime(2025, 8, 4, 0, m), f"C{m}") for m in (0, 45)]  # 00:15 has no mask
    jobs = plan_jobs(seviri, clm, t, done={t[0]})
    assert jobs == [Job(t[1], "S15", None), Job(t[3], "S45", "C45")]


def test_select_slots_window():
    slots = pd.date_range("2025-08-04", periods=8, freq="15min")
    got = select_slots(slots, datetime(2025, 8, 4, 0, 30), datetime(2025, 8, 4, 1, 0))
    assert got == [datetime(2025, 8, 4, 0, 30), datetime(2025, 8, 4, 0, 45)]
    assert len(select_slots(slots, None, None)) == 8
