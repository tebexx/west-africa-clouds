"""Reporting shared by every Task A training script, so all models are reported the same way:
the same metrics JSON layout, the same console table and the same MLflow run structure."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bora.config import SegConfig
from bora.evaluate.metrics import flat_metrics
from bora.tracking import start_run


def results_table(results: dict[str, dict]) -> str:
    """Console table of ``{split: Scoreboard.results()}``.

    The last column is what a model answering "cloudy" everywhere would score
    (IoU = accuracy = cloudy share): the floor any model must beat.
    """
    lines = [
        f"{'split':6} {'group':9} {'IoU':>6} {'F1':>6} {'acc':>6} {'prec':>6} {'recall':>6}"
        f"   {'always-cloudy IoU':>17}"
    ]
    for split, groups in results.items():
        for g, m in groups.items():
            lines.append(
                f"{split:6} {g:9} {m['iou']:6.3f} {m['f1']:6.3f} {m['accuracy']:6.3f} "
                f"{m['precision']:6.3f} {m['recall']:6.3f}   {m['cloudy_share']:17.3f}"
            )
    return "\n".join(lines)


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_jsonable), encoding="utf-8")
    return path


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def log_run(
    seg: SegConfig,
    name: str,
    params: dict,
    results: dict[str, dict],
    artifacts: list[Path],
    tags: dict[str, str],
    curves: dict[str, np.ndarray] | None = None,
) -> str:
    """One MLflow run: parameters, final metrics per split, per-step curves, files.

    ``curves`` (e.g. loss after each tree / epoch) are logged with ``step``, so MLflow draws them.
    Returns the run id.
    """
    import mlflow

    common = {
        "val_days": [str(d) for d in seg.split.val_days],
        "test_days": [str(d) for d in seg.split.test_days],
        "seed": seg.seed,
    }
    with start_run(seg.mlflow, name, tags=tags) as run:
        mlflow.log_params({**params, **common})
        for split, res in results.items():
            mlflow.log_metrics(flat_metrics(res, f"{split}_"))
        for key, values in (curves or {}).items():
            for step, v in enumerate(values):
                mlflow.log_metric(key, float(v), step=step)
        for path in artifacts:
            mlflow.log_artifact(str(path))
        return run.info.run_id
