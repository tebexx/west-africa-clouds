"""Download SEVIRI / CLM products from the EUMETSAT Data Store.

Features:
- credentials from ``.env`` (``EUMETSAT_CONSUMER_KEY`` / ``..._SECRET``), never from the repo
- downloads only the needed file inside each product zip (e.g. the ``.nat``), not the whole archive
- idempotent: existing files are skipped; partial downloads go to ``*.part``, renamed on success
- retry with exponential backoff on transient errors
- optional temporal subsampling (e.g. hourly frames for Task A)

Usage::

    bora-download --collection seviri --limit 1          # Phase 0 smoke test
    bora-download --collection clm --period summer_convection
"""

from __future__ import annotations

import argparse
import fnmatch
import logging
import os
import shutil
import time
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

from bora.config import PROJECT_ROOT, CollectionConfig, DataConfig, Period, load_data_config

log = logging.getLogger(__name__)


class ProductLike(Protocol):
    """Subset of ``eumdac.product.Product`` used here (makes testing without network easy)."""

    sensing_start: datetime

    @property
    def entries(self) -> Iterable[str]: ...

    def open(self, entry: str | None = None) -> Any: ...


# --------------------------------------------------------------------------------------
# Pure helpers (unit-tested)
# --------------------------------------------------------------------------------------


def select_entry(entries: Iterable[str], pattern: str | None) -> str | None:
    """Return the single entry matching ``pattern``; ``None`` means download the whole product."""
    if pattern is None:
        return None
    matches = [e for e in entries if fnmatch.fnmatch(Path(e).name, pattern)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one entry matching {pattern!r}, got {matches}")
    return matches[0]


def keep_by_sampling(t: datetime, sample_minutes: int, native_minutes: int = 15) -> bool:
    """Keep a timestep if it falls on the requested sampling grid (minutes since midnight).

    SEVIRI repeat cycles start at nominal slots (00, 15, 30, 45) but sensing_start has a few
    seconds/minutes of jitter, so we round to the nearest native slot first.
    """
    if sample_minutes <= native_minutes:
        return True
    minutes = t.hour * 60 + t.minute + t.second / 60
    slot = round(minutes / native_minutes) * native_minutes
    return slot % sample_minutes == 0


def is_permanent_error(err: Exception) -> bool:
    """Client errors (401 auth, 403 missing licence, 404) will not fix themselves: don't retry.

    eumdac errors carry the HTTP status in ``extra_info["status"]``. 429 (rate limit) is retried.
    """
    status = (getattr(err, "extra_info", None) or {}).get("status")
    return isinstance(status, int) and 400 <= status < 500 and status != 429


def retry(fn: Callable[[], Any], max_retries: int, backoff_seconds: float) -> Any:
    """Call ``fn`` with exponential backoff. Re-raises the last (or a permanent) error."""
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as err:  # eumdac raises several error types; network errors vary too
            if attempt == max_retries or is_permanent_error(err):
                raise
            wait = backoff_seconds * 2 ** (attempt - 1)
            log.warning(
                "attempt %d/%d failed (%s); retrying in %.0fs", attempt, max_retries, err, wait
            )
            time.sleep(wait)
    raise AssertionError("unreachable")


def download_product(
    product: ProductLike,
    out_dir: Path,
    entry_glob: str | None,
    max_retries: int = 5,
    backoff_seconds: float = 10,
) -> Path:
    """Download one product (or one entry inside it) into ``out_dir``. Skips existing files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = select_entry(product.entries, entry_glob)
    name = Path(entry).name if entry else f"{product}.zip"
    target = out_dir / name
    if target.exists() and target.stat().st_size > 0:
        log.info("skip (exists): %s", target.name)
        return target

    partial = target.with_suffix(target.suffix + ".part")

    def _do() -> None:
        with product.open(entry=entry) as src, partial.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)

    retry(_do, max_retries, backoff_seconds)
    partial.replace(target)
    log.info("downloaded: %s (%.1f MB)", target.name, target.stat().st_size / 1e6)
    return target


# --------------------------------------------------------------------------------------
# Data Store access
# --------------------------------------------------------------------------------------


def get_datastore() -> Any:
    """Authenticate with credentials from ``.env`` / environment."""
    import eumdac  # imported lazily so the pure helpers above work without the dependency

    load_dotenv(PROJECT_ROOT / ".env")
    key, secret = os.getenv("EUMETSAT_CONSUMER_KEY"), os.getenv("EUMETSAT_CONSUMER_SECRET")
    if not key or not secret:
        raise RuntimeError("EUMETSAT_CONSUMER_KEY / _SECRET not set: copy .env.example to .env")
    token = eumdac.AccessToken((key, secret))
    return eumdac.DataStore(token)


def iter_products(datastore: Any, coll: CollectionConfig, period: Period) -> Iterator[ProductLike]:
    collection = datastore.get_collection(coll.id)
    results = collection.search(dtstart=period.start, dtend=period.end)
    log.info("%s %s: %d products found", coll.id, period.name, results.total_results)
    # eumdac returns newest first; sort for reproducible, chronological processing
    for product in sorted(results, key=lambda p: p.sensing_start):
        if keep_by_sampling(product.sensing_start, coll.sample_minutes):
            yield product


def run(
    cfg: DataConfig, collection_key: str, period_name: str | None, limit: int | None
) -> list[Path]:
    coll = cfg.collections[collection_key]
    periods = [p for p in cfg.periods if period_name in (None, p.name)]
    if not periods:
        raise SystemExit(f"unknown period {period_name!r}")
    datastore = get_datastore()
    out: list[Path] = []
    for period in periods:
        out_dir = cfg.raw_dir / collection_key / period.name
        for product in iter_products(datastore, coll, period):
            out.append(
                download_product(
                    product,
                    out_dir,
                    coll.entry_glob,
                    cfg.download.max_retries,
                    cfg.download.backoff_seconds,
                )
            )
            if limit is not None and len(out) >= limit:
                return out
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "data.yaml"))
    parser.add_argument("--collection", required=True, help="key under 'collections' in data.yaml")
    parser.add_argument("--period", default=None, help="period name (default: all)")
    parser.add_argument("--limit", type=int, default=None, help="stop after N files (smoke tests)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_data_config(args.config)
    if args.collection not in cfg.collections:
        parser.error(f"unknown collection {args.collection!r}; choose from {list(cfg.collections)}")
    paths = run(cfg, args.collection, args.period, args.limit)
    log.info("done: %d files", len(paths))


if __name__ == "__main__":
    main()
