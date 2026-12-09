"""``bora-seg-train-all``: run every Task A model, each learned one once per seed, then summarise.

Equivalent to::

    bora-seg-threshold
    bora-seg-gbm  --seed S      # for every S in ``seeds`` of configs/seg.yaml
    bora-seg-unet --seed S
    bora-seg-summary
"""

from __future__ import annotations

import argparse
import gc
import logging

from bora.config import load_seg_config
from bora.evaluate import summary
from bora.train import gbm, threshold, unet

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skip", nargs="*", default=[], choices=["threshold", "gbm", "unet"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    seeds = load_seg_config().seeds
    if "threshold" not in args.skip:
        threshold.run()
    for seed in seeds:
        if "gbm" not in args.skip:
            log.info("=== gradient boosting, seed %d", seed)
            gbm.run(seed)
        if "unet" not in args.skip:
            log.info("=== U-Net, seed %d", seed)
            unet.run(seed)
        gc.collect()
    summary.main([])


if __name__ == "__main__":
    main()
