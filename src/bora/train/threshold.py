"""``bora-seg-threshold``: tune and evaluate the IR10.8 threshold baseline (Task A, baseline 1).

1. On the **validation** days, try every candidate threshold (``baselines.threshold.search_k``)
   and keep the one with the best ``select_by`` metric (IoU by default).
2. Score that single threshold on validation and, once, on the **test** days.
3. Write the metrics (JSON) and the validation curve (PNG) to ``outputs_dir`` and log
   parameters, metrics and both files to MLflow.

Usage::

    bora-seg-threshold
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bora.config import load_data_config, load_seg_config
from bora.datasets.seg import Block, feature_names, iter_blocks, split_time_indices
from bora.evaluate.metrics import Confusion, flat_metrics
from bora.evaluate.segmentation import evaluate_split
from bora.models.threshold import ThresholdModel, best_threshold, threshold_curve
from bora.preprocess.cube import open_cube
from bora.tracking import start_run

log = logging.getLogger(__name__)
MODEL_NAME = "threshold_ir108"


def _validation_pixels(ds, idx, seg) -> tuple[np.ndarray, np.ndarray]:
    """All labelled validation pixels: IR10.8 (K) and label. A day is ~6.6 M pixels, ~50 MB."""
    irs, labels = [], []
    for block in iter_blocks(ds, idx, ["IR_108"], [], seg.day_night):
        ok = ~np.isnan(block.label)
        irs.append(block.features[:, 0][ok])
        labels.append(block.label[ok])
    return np.concatenate(irs), np.concatenate(labels)


def plot_curve(curve: dict[float, Confusion], chosen: float, start: float, out: Path) -> Path:
    t = np.array(sorted(curve))
    fig, ax = plt.subplots(figsize=(8, 4))
    for metric, color in (("iou", "#4c78a8"), ("f1", "#54a24b"), ("accuracy", "#9d755d")):
        ax.plot(t, [curve[k].scores()[metric] for k in t], color=color, label=metric)
    ax.axvline(chosen, color="red", lw=1, label=f"chosen on validation: {chosen:.0f} K")
    ax.axvline(start, color="gray", lw=1, ls=":", label=f"starting guess: {start:.0f} K")
    ax.set_xlabel("IR10.8 threshold (K): colder pixels are called cloudy")
    ax.set_ylabel("score on validation days")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title("Baseline 1: choosing the IR10.8 threshold on the validation days")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def run() -> dict:
    data, seg = load_data_config(), load_seg_config()
    tcfg = seg.baselines.threshold
    ds = open_cube(data.cube_path)
    idx = split_time_indices(ds["time"].values, seg.split)

    # 1. choose the threshold on validation (test is not touched here)
    ir, y = _validation_pixels(ds, idx["val"], seg)
    curve = threshold_curve(ir, y, np.array(tcfg.candidates()))
    chosen = best_threshold(curve, tcfg.select_by)
    log.info("best threshold on validation (%s): %.1f K", tcfg.select_by, chosen)

    # 2. score the chosen threshold on every labelled pixel of validation and test
    model = ThresholdModel(chosen)
    ir_pos = feature_names(seg.features.channels, seg.features.extra).index("IR_108")

    def predict(block: Block) -> np.ndarray:
        return model.predict(block.features[:, ir_pos])

    results = {split: evaluate_split(predict, ds, idx[split], seg) for split in ("val", "test")}

    # 3. save and log
    out_dir = seg.outputs_dir / MODEL_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_png = plot_curve(curve, chosen, tcfg.ir108_k, out_dir / "validation_curve.png")
    metrics_json = out_dir / "metrics.json"
    payload = {
        "model": MODEL_NAME,
        "threshold_k": chosen,
        "selected_by": tcfg.select_by,
        "validation_curve": {f"{k:.1f}": curve[k].scores() for k in sorted(curve)},
        "results": results,
    }
    metrics_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    import mlflow

    with start_run(seg.mlflow, MODEL_NAME, tags={"task": "A", "kind": "baseline"}):
        mlflow.log_params(
            {
                "model": MODEL_NAME,
                "threshold_k": chosen,
                "search_k": list(tcfg.search_k),
                "select_by": tcfg.select_by,
                "val_days": [str(d) for d in seg.split.val_days],
                "test_days": [str(d) for d in seg.split.test_days],
            }
        )
        mlflow.log_metrics(flat_metrics(results["val"], "val_"))
        mlflow.log_metrics(flat_metrics(results["test"], "test_"))
        mlflow.log_artifact(str(metrics_json))
        mlflow.log_artifact(str(curve_png))
    log.info("written: %s, %s", metrics_json, curve_png)
    return payload


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    payload = run()
    print(f"\nthreshold: {payload['threshold_k']:.0f} K (chosen on validation)")
    # "always cloudy" scores IoU = accuracy = cloudy share: the floor any model must beat
    print(
        f"{'split':6} {'group':9} {'IoU':>6} {'F1':>6} {'acc':>6} {'prec':>6} {'recall':>6}"
        f"   {'always-cloudy IoU':>17}"
    )
    for split, groups in payload["results"].items():
        for g, m in groups.items():
            print(
                f"{split:6} {g:9} {m['iou']:6.3f} {m['f1']:6.3f} {m['accuracy']:6.3f} "
                f"{m['precision']:6.3f} {m['recall']:6.3f}   {m['cloudy_share']:17.3f}"
            )


if __name__ == "__main__":
    main()
