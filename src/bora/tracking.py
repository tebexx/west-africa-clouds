"""MLflow experiment tracking, configured from ``configs/*.yaml``.

Every training script opens a run with :func:`start_run` and logs its parameters, metrics and
figures, so each number in the README can be traced back to the exact run that produced it.
Runs live locally (``mlflow.db`` + ``mlruns/``, both git-ignored). Browse them with::

    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import os
from contextlib import contextmanager

from bora.config import MlflowConfig

# quiet MLflow's console banner; set at import time, before any module imports mlflow
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


@contextmanager
def start_run(cfg: MlflowConfig, run_name: str, tags: dict[str, str] | None = None):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{cfg.tracking_db.as_posix()}")
    if mlflow.get_experiment_by_name(cfg.experiment) is None:
        cfg.artifact_dir.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(cfg.experiment, artifact_location=cfg.artifact_dir.as_uri())
    mlflow.set_experiment(cfg.experiment)
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        yield run
