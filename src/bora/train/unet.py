"""``bora-seg-unet``: train and evaluate the U-Net (Task A, the main model).

1. Feature mean / std from train pixels only; train and validation days loaded as normalised images.
2. Each epoch: ``patches_per_epoch`` random 64x64 crops from the train days (with flips/rotations).
   After each epoch: loss and IoU on the **whole** validation day.
3. Early stopping: keep the weights of the epoch with the lowest validation loss; stop after
   ``patience`` epochs without improvement.
4. Choose the cloud-probability cut-off on validation, then score on validation and, once, on test.
5. Save weights (+ normaliser), metrics and figures under ``outputs_dir/unet``; log all to MLflow,
   including the per-epoch curves.

Usage::

    bora-seg-unet              # GPU if available (much faster), otherwise CPU
    bora-seg-unet --seed 7     # another seed (outputs go to outputs_dir/unet/seed_7)
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bora.config import load_data_config, load_seg_config
from bora.datasets.patches import (
    IGNORE,
    Normalizer,
    PatchDataset,
    SplitImages,
    load_split,
)
from bora.datasets.seg import Block, sample_pixels, split_time_indices
from bora.evaluate.metrics import Confusion, best_cutoff, sweep
from bora.evaluate.segmentation import evaluate_split
from bora.models.unet import UNet, count_parameters, masked_bce, predict_proba
from bora.preprocess.cube import open_cube
from bora.train.common import log_run, plot_cutoff_curve, results_table, write_json

log = logging.getLogger(__name__)
MODEL_NAME = "unet"


def _seed_everything(seed: int) -> None:
    # numpy randomness already uses seeded Generators (sampling, crops); this covers PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model: UNet, images: SplitImages, amp: bool, batch: int = 16) -> dict[str, float]:
    """Loss and IoU (cut-off 0.5) over every labelled pixel of the given images."""
    model.eval()
    device = next(model.parameters()).device
    m = 2**model.depth
    _, _, h, w = images.features.shape
    loss_sum, n, conf = 0.0, 0, Confusion()
    for i in range(0, images.features.shape[0], batch):
        x = torch.from_numpy(images.features[i : i + batch]).to(device, torch.float32)
        y = torch.from_numpy(images.labels[i : i + batch]).to(device)
        x = F.pad(x, (0, (-w) % m, 0, (-h) % m), mode="reflect")
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)[:, :h, :w].float()
        ok = y != IGNORE
        k = int(ok.sum())
        loss_sum += float(masked_bce(logits, y)) * k
        n += k
        conf += Confusion.from_arrays((y[ok] == 1).cpu().numpy(), (logits[ok] > 0).cpu().numpy())
    return {"loss": loss_sum / max(n, 1), "iou": conf.scores()["iou"]}


def train_model(model, train_imgs, val_imgs, ucfg, seed, device) -> tuple[UNet, dict]:
    data = PatchDataset(train_imgs, ucfg.patch_size, ucfg.patches_per_epoch, ucfg.augment, seed)
    loader = DataLoader(data, batch_size=ucfg.batch_size, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=ucfg.lr, weight_decay=ucfg.weight_decay)
    use_amp = ucfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    # cosine schedule, updated after every batch: the step size shrinks smoothly from lr to ~0
    # over all planned epochs, so the weights settle instead of bouncing around the minimum
    steps = ucfg.epochs * len(loader)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        if ucfg.lr_schedule == "cosine"
        else None
    )
    history = {"train_loss": [], "val_loss": [], "val_iou": [], "lr": [], "epoch_seconds": []}
    best_loss, best_state, best_epoch, waited = float("inf"), None, -1, 0

    for epoch in range(ucfg.epochs):
        t0 = time.monotonic()
        model.train()
        losses = []
        lr_epoch = opt.param_groups[0]["lr"]
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(x)
            loss = masked_bce(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            losses.append(loss.detach().item())
        val = validate(model, val_imgs, ucfg.amp)
        secs = time.monotonic() - t0
        for key, v in (
            ("train_loss", float(np.mean(losses))),
            ("val_loss", val["loss"]),
            ("val_iou", val["iou"]),
            ("lr", lr_epoch),
            ("epoch_seconds", secs),
        ):
            history[key].append(v)
        improved = val["loss"] < best_loss
        if improved:
            best_loss, best_epoch, waited = val["loss"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
        log.info(
            "epoch %2d  lr %.1e  train loss %.4f  val loss %.4f  val IoU %.3f  (%.0f s)%s",
            epoch,
            lr_epoch,
            history["train_loss"][-1],
            val["loss"],
            val["iou"],
            secs,
            "  *best*" if improved else "",
        )
        if waited >= ucfg.patience:
            log.info("early stopping: no better validation loss for %d epochs", ucfg.patience)
            break
    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    return model, history


def plot_history(history: dict, out: Path) -> Path:
    ep = np.arange(len(history["train_loss"]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(ep, history["train_loss"], color="#4c78a8", label="train (random crops)")
    a1.plot(ep, history["val_loss"], color="#e45756", label="validation day")
    a2.plot(ep, history["val_iou"], color="#54a24b", label="validation IoU (cut-off 0.5)")
    lr_ax = a2.twinx()
    lr_ax.plot(ep, history["lr"], color="gray", alpha=0.5, label="learning rate")
    lr_ax.set_ylabel("learning rate", color="gray")
    for a in (a1, a2):
        a.axvline(history["best_epoch"], color="gray", ls=":", label="kept (lowest val. loss)")
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend()
    a1.set_ylabel("loss (binary cross-entropy)")
    a2.set_ylabel("IoU")
    fig.suptitle("U-Net training: early stopping on the validation day")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def run(seed: int | None = None) -> dict:
    data, seg = load_data_config(), load_seg_config()
    seed = seg.seed if seed is None else seed
    ucfg = seg.unet
    _seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    ds = open_cube(data.cube_path)
    idx = split_time_indices(ds["time"].values, seg.split)
    feats = (seg.features.channels, seg.features.extra, seg.day_night)

    # 1. normaliser from train pixels only, then the images
    t0 = time.monotonic()
    norm = Normalizer.fit(sample_pixels(ds, idx["train"], *feats, ucfg.norm_pixels, seed))
    train_imgs = load_split(ds, idx["train"], *feats, norm)
    val_imgs = load_split(ds, idx["val"], *feats, norm)
    log.info(
        "loaded %d train + %d val images (%.1f GB) in %.0f s",
        len(train_imgs.time_index),
        len(val_imgs.time_index),
        (train_imgs.features.nbytes + val_imgs.features.nbytes) / 1e9,
        time.monotonic() - t0,
    )

    # 2-3. train with early stopping
    n_feat = train_imgs.features.shape[1]
    model = UNet(n_feat, ucfg.base_channels, ucfg.depth).to(device)
    log.info("U-Net with %d trainable parameters", count_parameters(model))
    t0 = time.monotonic()
    model, history = train_model(model, train_imgs, val_imgs, ucfg, seed, device)
    train_s = time.monotonic() - t0
    del train_imgs  # free ~1.5 GB before evaluation

    # 4. cut-off on validation, then scores
    p_val = predict_proba(model, torch.from_numpy(val_imgs.features), amp=ucfg.amp).numpy()
    ok = val_imgs.labels != IGNORE
    curve = sweep(p_val[ok], val_imgs.labels[ok], ucfg.candidates(), cloudy_if="above")
    cutoff = best_cutoff(curve, ucfg.select_by)
    log.info("best cut-off on validation (%s): %.2f", ucfg.select_by, cutoff)

    def predict(block: Block) -> np.ndarray:
        x = torch.from_numpy(norm.apply(block.features))
        return predict_proba(model, x, amp=ucfg.amp).numpy() >= cutoff

    results = {split: evaluate_split(predict, ds, idx[split], seg) for split in ("val", "test")}

    # 5. save and log
    out_dir = seg.outputs_dir / MODEL_NAME / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = out_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_channels": n_feat,
            "config": ucfg.model_dump(),
            "normalizer": norm.to_dict(),
            "features": [*seg.features.channels, *seg.features.extra],
            "cutoff": cutoff,
        },
        weights,
    )
    figs = [
        plot_history(history, out_dir / "training_curves.png"),
        plot_cutoff_curve(curve, cutoff, out_dir / "validation_cutoff_curve.png", "U-Net"),
    ]
    payload = {
        "model": MODEL_NAME,
        "seed": seed,
        "parameters": count_parameters(model),
        "best_epoch": history["best_epoch"],
        "epochs_run": len(history["train_loss"]),
        "train_seconds": round(train_s, 1),
        "device": str(device),
        "cutoff": cutoff,
        "selected_by": ucfg.select_by,
        "history": history,
        "validation_cutoff_curve": {f"{k:.2f}": curve[k].scores() for k in sorted(curve)},
        "results": results,
    }
    metrics_json = write_json(out_dir / "metrics.json", payload)
    log_run(
        seg,
        f"{MODEL_NAME}_seed{seed}",
        params={
            "model": MODEL_NAME,
            **{k: v for k, v in ucfg.model_dump().items() if k != "prob_search"},
            "parameters": count_parameters(model),
            "best_epoch": history["best_epoch"],
            "cutoff": cutoff,
            "device": str(device),
        },
        results=results,
        artifacts=[metrics_json, *figs, weights],
        tags={"task": "A", "kind": "model", "model": MODEL_NAME},
        curves={k: np.asarray(history[k]) for k in ("train_loss", "val_loss", "val_iou", "lr")},
        seed=seed,
    )
    log.info("written to %s", out_dir)
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, help="default: seed in configs/seg.yaml")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = run(args.seed)
    print(
        f"\nU-Net (seed {p['seed']}): {p['parameters']:,} parameters, "
        f"best epoch {p['best_epoch']} of "
        f"{p['epochs_run']} ({p['train_seconds']:.0f} s on {p['device']}), "
        f"cut-off {p['cutoff']:.2f} (chosen on validation)"
    )
    print(results_table(p["results"]))


if __name__ == "__main__":
    main()
