"""Build the data cube: download -> crop to the study area -> write into the cube -> delete.

For every 15-min slot of the study periods, a worker process:

1. downloads the SEVIRI Native file and the matching Cloud Mask into a private work folder,
2. reprojects both onto the study-area grid (a few MB instead of ~270 MB),
3. writes them into the slot's own chunk of the Zarr cube (``present = True``),
4. deletes the raw files (unless ``download.keep_raw`` is true).

Properties:

- **resumable**: slots already ``present`` in the cube are skipped, so an interrupted run is
  simply started again;
- **parallel**: each slot is an independent job and each timestep is its own Zarr chunk, so
  workers never write the same file;
- **bounded disk use**: at most ``workers`` slots of raw files exist at any time (~300 MB each).

Usage::

    bora-build-cube --dry-run                                     # show the plan, download nothing
    bora-build-cube --start 2025-08-04T00:00 --end 2025-08-04T03:00 --workers 3   # small test
    bora-build-cube                                               # everything (hours!)
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from bora.config import DataConfig, Period, load_area_config, load_data_config

log = logging.getLogger(__name__)

SLOT_MINUTES = 15


# --------------------------------------------------------------------------------------
# Planning (pure, unit-tested)
# --------------------------------------------------------------------------------------


def slot_of(t: datetime, minutes: int = SLOT_MINUTES) -> datetime:
    """Nominal slot of a product: its sensing start rounded to the nearest ``minutes``.

    SEVIRI sensing_start is a few seconds after the slot (e.g. 00:00:09 for slot 00:00).
    """
    ts = pd.Timestamp(t).tz_localize(None) if pd.Timestamp(t).tzinfo else pd.Timestamp(t)
    return ts.round(f"{minutes}min").to_pydatetime()


@dataclass(frozen=True)
class Job:
    slot: datetime
    seviri_id: str
    clm_id: str | None  # the cube can still be filled when the cloud mask is missing


def plan_jobs(
    seviri: Iterable[tuple[datetime, str]],
    clm: Iterable[tuple[datetime, str]],
    slots: Iterable[datetime],
    done: set[datetime],
) -> list[Job]:
    """Match SEVIRI and CLM products to cube slots; skip slots already written.

    ``seviri`` / ``clm`` are ``(sensing_start, product_id)`` pairs. Slots without a SEVIRI
    product are left out (they stay ``present = False`` in the cube).
    """
    sev_by_slot = {slot_of(t): pid for t, pid in seviri}
    clm_by_slot = {slot_of(t): pid for t, pid in clm}
    return [
        Job(s, sev_by_slot[s], clm_by_slot.get(s))
        for s in sorted(slots)
        if s in sev_by_slot and s not in done
    ]


def select_slots(
    all_slots: pd.DatetimeIndex, start: datetime | None, end: datetime | None
) -> list[datetime]:
    keep = np.ones(len(all_slots), dtype=bool)
    if start is not None:
        keep &= all_slots >= pd.Timestamp(start)
    if end is not None:
        keep &= all_slots < pd.Timestamp(end)
    return [t.to_pydatetime() for t in all_slots[keep]]


# --------------------------------------------------------------------------------------
# Worker (runs in a separate process)
# --------------------------------------------------------------------------------------

_W: dict[str, Any] = {}  # per-process state, filled by _init_worker


def _init_worker(dask_threads: int) -> None:
    import dask

    from bora.ingest.download import get_datastore
    from bora.preprocess.grid import build_area

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("satpy").setLevel(logging.WARNING)
    logging.getLogger("pyresample").setLevel(logging.WARNING)
    dask.config.set(scheduler="threads", num_workers=dask_threads)
    _W["data"] = load_data_config()
    _W["area_cfg"] = load_area_config()
    _W["area"] = build_area(_W["area_cfg"])
    _W["datastore"] = get_datastore()
    _W["lonlat"] = _W["area"].get_lonlats()


def _process(job: Job) -> tuple[Job, str, float]:
    """Download, crop, write and clean up one slot. Never raises: returns a status string."""
    from bora.ingest.download import download_product
    from bora.preprocess.clm import load_clm_on_grid
    from bora.preprocess.cube import write_timestep
    from bora.preprocess.seviri import load_seviri_on_grid

    cfg: DataConfig = _W["data"]
    ds = _W["datastore"]
    area, acfg = _W["area"], _W["area_cfg"]
    lons, lats = _W["lonlat"]
    work = cfg.raw_dir / "work" / job.slot.strftime("%Y%m%dT%H%M")
    t0 = time.monotonic()
    try:
        sev_coll, clm_coll = cfg.collections["seviri"], cfg.collections["clm"]
        dl = {
            "max_retries": cfg.download.max_retries,
            "backoff_seconds": cfg.download.backoff_seconds,
        }
        sev_file = download_product(
            ds.get_product(sev_coll.id, job.seviri_id), work, sev_coll.entry_glob, **dl
        )
        clm = None
        if job.clm_id is not None:
            clm_file = download_product(
                ds.get_product(clm_coll.id, job.clm_id), work, clm_coll.entry_glob, **dl
            )
            clm = load_clm_on_grid(clm_file, area, acfg.resampling)
        seviri = load_seviri_on_grid(sev_file, area, cfg.channels, acfg.resampling)
        write_timestep(cfg.cube_path, job.slot, seviri, clm, lats, lons)
        status = "ok" if clm is not None else "ok (no cloud mask)"
    except Exception as err:  # keep going: the slot stays missing and is retried next run
        status = f"FAILED: {type(err).__name__}: {err}"
    finally:
        if not cfg.download.keep_raw:
            shutil.rmtree(work, ignore_errors=True)
    return job, status, time.monotonic() - t0


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def _search(
    datastore: Any, collection_id: str, periods: list[Period]
) -> list[tuple[datetime, str]]:
    coll = datastore.get_collection(collection_id)
    found = []
    for p in periods:
        # one extra slot at the end: products are matched by rounded sensing start
        res = coll.search(dtstart=p.start, dtend=p.end + timedelta(minutes=SLOT_MINUTES))
        found += [(prod.sensing_start, str(prod)) for prod in res]
    log.info("%s: %d products found", collection_id, len(found))
    return found


def run(
    start: datetime | None = None,
    end: datetime | None = None,
    workers: int | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    from bora.ingest.download import get_datastore
    from bora.preprocess.cube import create_cube, expected_times
    from bora.preprocess.grid import build_area

    cfg = load_data_config()
    workers = workers or cfg.download.workers
    all_slots = expected_times(cfg.periods, SLOT_MINUTES)
    slots = select_slots(all_slots, start, end)
    if not slots:
        raise SystemExit("no slot of the study periods falls in the requested window")

    create_cube(cfg.cube_path, build_area(load_area_config()), cfg.channels, all_slots)
    work_root = cfg.raw_dir / "work"
    if not cfg.download.keep_raw and work_root.exists() and not dry_run:
        # leftovers of an interrupted run: their slots are not present and will be redone
        shutil.rmtree(work_root, ignore_errors=True)
    import xarray as xr

    cube = xr.open_zarr(cfg.cube_path, consolidated=False)
    done = {pd.Timestamp(t).to_pydatetime() for t in cube["time"].values[cube["present"].values]}

    periods = [p for p in cfg.periods if not (p.end <= slots[0] or p.start > slots[-1])]
    window = [
        Period(
            name=p.name,
            start=max(p.start, slots[0]),
            end=min(p.end, slots[-1] + timedelta(minutes=SLOT_MINUTES)),
        )
        for p in periods
    ]
    datastore = get_datastore()
    seviri = _search(datastore, cfg.collections["seviri"].id, window)
    clm = _search(datastore, cfg.collections["clm"].id, window)
    jobs = plan_jobs(seviri, clm, slots, done)
    n_done = sum(s in done for s in slots)
    n_nodata = len(slots) - n_done - len(jobs)
    log.info(
        "slots in window: %d | already in cube: %d | no SEVIRI product: %d | to do: %d "
        "(%d without cloud mask) | workers: %d",
        len(slots),
        n_done,
        n_nodata,
        len(jobs),
        sum(j.clm_id is None for j in jobs),
        workers,
    )
    counts = {"window": len(slots), "already": n_done, "no_product": n_nodata, "ok": 0, "failed": 0}
    if dry_run or not jobs:
        return counts

    t_start = time.monotonic()
    dask_threads = max(1, (os_cpus() // workers))
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(dask_threads,)) as pool:
        futures = [pool.submit(_process, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            job, status, secs = fut.result()
            counts["failed" if status.startswith("FAILED") else "ok"] += 1
            elapsed = time.monotonic() - t_start
            eta = elapsed / k * (len(jobs) - k)
            log.info(
                "[%d/%d] %s %s (%.0fs) | ETA %s",
                k,
                len(jobs),
                job.slot.strftime("%Y-%m-%d %H:%M"),
                status,
                secs,
                timedelta(seconds=round(eta)),
            )
    log.info("finished in %s: %s", timedelta(seconds=round(time.monotonic() - t_start)), counts)
    return counts


def os_cpus() -> int:
    import os

    return os.cpu_count() or 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--start", type=datetime.fromisoformat, help="UTC, e.g. 2025-08-04T00:00")
    parser.add_argument("--end", type=datetime.fromisoformat, help="UTC, exclusive")
    parser.add_argument("--workers", type=int, help="parallel slots (default: data.yaml)")
    parser.add_argument("--dry-run", action="store_true", help="search and plan only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    counts = run(args.start, args.end, args.workers, args.dry_run)
    if counts["failed"]:
        raise SystemExit(1)  # some slots failed: a second run retries only those


if __name__ == "__main__":
    main()
