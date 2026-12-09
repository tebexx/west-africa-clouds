"""``bora-seg-summary``: one comparison table of every Task A model, mean +- std over seeds.

Reads the ``metrics.json`` files written by the training scripts:

- ``threshold_ir108/metrics.json`` (deterministic, one run),
- ``<model>/seed_<n>/metrics.json`` for the learned models (one run per seed),

and writes ``summary.md`` (a Markdown table for the README) and ``summary.json`` next to them.
The "always cloudy" row is what a model answering "cloudy" everywhere would score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bora.config import load_seg_config

MODELS = {  # folder -> display name, in table order
    "threshold_ir108": "Threshold on IR10.8",
    "gbm_pixel": "Gradient boosting (per pixel)",
    "unet": "U-Net",
}
GROUPS = ("all", "day", "twilight", "night")


def collect(outputs_dir: Path) -> dict[str, list[dict]]:
    """``{model folder: [metrics.json payload, one per run]}`` for the models found."""
    runs: dict[str, list[dict]] = {}
    for folder in MODELS:
        files = sorted((outputs_dir / folder).glob("seed_*/metrics.json"))
        if not files and (outputs_dir / folder / "metrics.json").exists():
            files = [outputs_dir / folder / "metrics.json"]
        if files:
            runs[folder] = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return runs


def aggregate(runs: dict[str, list[dict]], split: str, metric: str = "iou") -> dict:
    """``{model: {group: {"mean", "std", "n", "values"}}}`` (std is 0 for a single run)."""
    out: dict = {}
    for model, payloads in runs.items():
        out[model] = {}
        for g in GROUPS:
            v = np.array([p["results"][split][g][metric] for p in payloads], dtype=float)
            out[model][g] = {
                "mean": float(v.mean()),
                "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "n": len(v),
                "values": v.round(4).tolist(),
            }
    # base rate from any run: identical for every model (same pixels)
    first = next(iter(runs.values()))[0]["results"][split]
    out["always_cloudy"] = {
        g: {"mean": first[g]["cloudy_share"], "std": 0.0, "n": 1, "values": []} for g in GROUPS
    }
    return out


def markdown_table(agg: dict, title: str) -> str:
    def cell(m: dict) -> str:
        return f"{m['mean']:.3f}" if m["n"] == 1 else f"{m['mean']:.3f} ± {m['std']:.3f}"

    names = {"always_cloudy": '"Always cloudy" (reference)', **MODELS}
    lines = [
        f"**{title}**",
        "",
        "| Model | runs | all | day | twilight | night |",
        "|---|---|---|---|---|---|",
    ]
    for key in ("always_cloudy", *MODELS):
        if key in agg:
            n = agg[key]["all"]["n"] if key != "always_cloudy" else "-"
            lines.append(
                f"| {names[key]} | {n} | " + " | ".join(cell(agg[key][g]) for g in GROUPS) + " |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    seg = load_seg_config()
    runs = collect(seg.outputs_dir)
    if not runs:
        raise SystemExit(f"no results under {seg.outputs_dir}: run the training scripts first")
    summary = {split: aggregate(runs, split) for split in ("test", "val")}
    md = "\n\n".join(
        [
            markdown_table(summary["test"], "Test days (8-10 Aug 2025): IoU of the cloudy class"),
            markdown_table(summary["val"], "Validation day (3 Sep 2025): IoU of the cloudy class"),
        ]
    )
    (seg.outputs_dir / "summary.md").write_text(md + "\n", encoding="utf-8")
    (seg.outputs_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
