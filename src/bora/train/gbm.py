"""``bora-seg-gbm``: train and evaluate the per-pixel gradient-boosting baseline (Task A).

1. Sample ``max_pixels`` labelled pixels from the train days and ``val_pixels`` from the
   validation day (the same number from every slot).
2. Fit gradient-boosted trees; the number of trees is set by early stopping on validation.
3. On **all** validation pixels, choose the cloud-probability cut-off with the best ``select_by``
   metric (like the threshold baseline chooses its temperature).
4. Score that model + cut-off on validation and, once, on the test days.
5. Permutation importance on validation: how much IoU drops when one feature is shuffled.
6. Save metrics (JSON), figures and the model under ``outputs_dir/gbm``; log all to MLflow.

Usage::

    bora-seg-gbm
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance

from bora.config import load_data_config, load_seg_config
from bora.datasets.seg import Block, iter_blocks, sample_pixels, split_time_indices
from bora.evaluate.metrics import Confusion, best_cutoff, sweep
from bora.evaluate.segmentation import evaluate_split
from bora.models.gbm import fit_gbm, learning_curve, predict_proba_image
from bora.preprocess.cube import open_cube
from bora.train.common import log_run, results_table, write_json

log = logging.getLogger(__name__)
MODEL_NAME = "gbm_pixel"
IMPORTANCE_PIXELS = 200_000  # validation pixels used for permutation importance


def _validation_probabilities(model, ds, idx, seg) -> tuple[np.ndarray, np.ndarray]:
    """Cloud probability and label of every labelled validation pixel."""
    probs, labels = [], []
    for block in iter_blocks(ds, idx, seg.features.channels, seg.features.extra, seg.day_night):
        ok = ~np.isnan(block.label)
        probs.append(predict_proba_image(model, block.features)[ok])
        labels.append(block.label[ok])
    return np.concatenate(probs), np.concatenate(labels)


def plot_learning_curve(curve: dict[str, np.ndarray], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    trees = np.arange(len(curve["train"]))
    ax.plot(trees, curve["train"], label="train days", color="#4c78a8")
    ax.plot(trees, curve["val"], label="validation day", color="#e45756")
    best = int(np.argmin(curve["val"]))
    ax.axvline(best, color="gray", ls=":", label=f"lowest validation loss: {best} trees")
    ax.set_xlabel("number of trees")
    ax.set_ylabel("log-loss (lower = better)")
    ax.set_title("Baseline 2 (gradient boosting): learning curve with early stopping")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_cutoff_curve(curve: dict[float, Confusion], chosen: float, out: Path) -> Path:
    c = np.array(sorted(curve))
    fig, ax = plt.subplots(figsize=(8, 4))
    for metric, color in (("iou", "#4c78a8"), ("f1", "#54a24b"), ("accuracy", "#9d755d")):
        ax.plot(c, [curve[k].scores()[metric] for k in c], color=color, label=metric)
    ax.axvline(chosen, color="red", lw=1, label=f"chosen on validation: {chosen:.2f}")
    ax.set_xlabel("cloud-probability cut-off: pixels above it are called cloudy")
    ax.set_ylabel("score on validation day")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center")
    ax.set_title("Baseline 2: choosing the probability cut-off on validation")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_importance(names: list[str], mean: np.ndarray, std: np.ndarray, out: Path) -> Path:
    order = np.argsort(mean)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(np.array(names)[order], mean[order], xerr=std[order], color="#4c78a8")
    ax.set_xlabel("drop in validation IoU when the feature is shuffled")
    ax.set_title("Baseline 2: which features the model relies on")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def run() -> dict:
    data, seg = load_data_config(), load_seg_config()
    gcfg = seg.baselines.gbm
    ds = open_cube(data.cube_path)
    idx = split_time_indices(ds["time"].values, seg.split)
    feats = (seg.features.channels, seg.features.extra, seg.day_night)

    # 1. pixel samples (train and validation are separate days: no leakage into early stopping)
    train = sample_pixels(ds, idx["train"], *feats, gcfg.max_pixels, seg.seed)
    val = sample_pixels(ds, idx["val"], *feats, gcfg.val_pixels, seg.seed)
    log.info("pixels: train %d, validation (early stopping) %d", len(train.y), len(val.y))

    # 2. fit
    t0 = time.monotonic()
    model = fit_gbm(train.X, train.y, val.X, val.y, gcfg, seg.seed)
    fit_s = time.monotonic() - t0
    log.info("fitted %d trees in %.0f s", model.n_iter_, fit_s)

    # 3. probability cut-off on all validation pixels
    p_val, y_val = _validation_probabilities(model, ds, idx["val"], seg)
    curve = sweep(p_val, y_val, gcfg.candidates(), cloudy_if="above")
    cutoff = best_cutoff(curve, gcfg.select_by)
    log.info("best cut-off on validation (%s): %.2f", gcfg.select_by, cutoff)

    # 4. score on validation and test
    def predict(block: Block) -> np.ndarray:
        return predict_proba_image(model, block.features) >= cutoff

    t0 = time.monotonic()
    results = {split: evaluate_split(predict, ds, idx[split], seg) for split in ("val", "test")}
    log.info("evaluated val + test in %.0f s", time.monotonic() - t0)

    # 5. permutation importance (validation sample, default 0.5 cut-off, IoU = "jaccard")
    rng = np.random.default_rng(seg.seed)
    sub = rng.choice(len(val.y), min(IMPORTANCE_PIXELS, len(val.y)), replace=False)
    imp = permutation_importance(
        model, val.X[sub], val.y[sub], scoring="jaccard", n_repeats=3, random_state=seg.seed
    )

    # 6. save and log
    out_dir = seg.outputs_dir / MODEL_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    lc = learning_curve(model)
    figs = [
        plot_learning_curve(lc, out_dir / "learning_curve.png"),
        plot_cutoff_curve(curve, cutoff, out_dir / "validation_cutoff_curve.png"),
        plot_importance(
            train.feature_names,
            imp.importances_mean,
            imp.importances_std,
            out_dir / "feature_importance.png",
        ),
    ]
    model_path = out_dir / "model.joblib"
    joblib.dump(model, model_path)
    payload = {
        "model": MODEL_NAME,
        "n_trees": int(model.n_iter_),
        "fit_seconds": round(fit_s, 1),
        "train_pixels": len(train.y),
        "cutoff": cutoff,
        "selected_by": gcfg.select_by,
        "feature_importance_iou_drop": dict(
            zip(train.feature_names, imp.importances_mean.round(4).tolist(), strict=True)
        ),
        "validation_cutoff_curve": {f"{k:.2f}": curve[k].scores() for k in sorted(curve)},
        "results": results,
    }
    metrics_json = write_json(out_dir / "metrics.json", payload)
    log_run(
        seg,
        MODEL_NAME,
        params={
            "model": MODEL_NAME,
            "features": train.feature_names,
            "max_iter": gcfg.max_iter,
            "learning_rate": gcfg.learning_rate,
            "max_leaf_nodes": gcfg.max_leaf_nodes,
            "n_iter_no_change": gcfg.n_iter_no_change,
            "train_pixels": len(train.y),
            "n_trees": int(model.n_iter_),
            "cutoff": cutoff,
            "select_by": gcfg.select_by,
        },
        results=results,
        artifacts=[metrics_json, *figs, model_path],
        tags={"task": "A", "kind": "baseline"},
        curves={"train_logloss": lc["train"], "val_logloss": lc["val"]},
    )
    log.info("written to %s", out_dir)
    return payload


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    payload = run()
    print(
        f"\n{payload['n_trees']} trees ({payload['fit_seconds']:.0f} s), "
        f"cut-off {payload['cutoff']:.2f} (chosen on validation)"
    )
    print(results_table(payload["results"]))
    print("\nfeature importance (IoU drop when shuffled):")
    imp = payload["feature_importance_iou_drop"]
    for name, v in sorted(imp.items(), key=lambda kv: -kv[1]):
        print(f"  {name:20} {v:.4f}")


if __name__ == "__main__":
    main()
