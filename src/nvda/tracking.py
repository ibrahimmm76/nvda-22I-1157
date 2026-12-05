"""MLflow logging. Falls back to a local file store if the tracking server is unreachable,
so a monitoring outage can never block training or serving."""
from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)
EXPERIMENT = "nvda-direction"


def _server_alive(uri: str) -> bool:
    if not uri.startswith("http"):
        return True
    try:
        import requests
        return requests.get(uri.rstrip("/") + "/health", timeout=2).ok
    except Exception:
        return False


def log_training_run(*, tracking_uri: str, fallback_dir: Path, run_name: str, params: dict,
                     metrics: dict, tags: dict, model_path: Path | None = None,
                     extra_artifacts: dict[str, str] | None = None) -> str | None:
    """Log one run. Returns the MLflow run id (None if MLflow is completely unavailable)."""
    try:
        import mlflow
    except ImportError:  # pragma: no cover
        log.warning("mlflow not installed; run not tracked")
        return None
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    uri = tracking_uri if tracking_uri and _server_alive(tracking_uri) else \
        Path(fallback_dir).resolve().as_uri()
    if tracking_uri and uri != tracking_uri:
        tags = {**tags, "tracking_fallback": "local_file_store"}
        log.warning("MLflow server %s unreachable; logging to %s", tracking_uri, uri)
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                                if isinstance(v, (int, float)) and v == v})
            mlflow.set_tags({k: str(v) for k, v in tags.items()})
            if model_path and Path(model_path).exists():
                mlflow.log_artifact(str(model_path), artifact_path="model")
            for name, text in (extra_artifacts or {}).items():
                mlflow.log_text(text, name)
            return run.info.run_id
    except Exception as exc:
        log.error("MLflow logging failed: %s", exc)
        return None


def tag_run(tracking_uri: str, fallback_dir: Path, run_id: str | None, tags: dict) -> None:
    if not run_id:
        return
    try:
        import mlflow
        uri = tracking_uri if tracking_uri and _server_alive(tracking_uri) else \
            Path(fallback_dir).resolve().as_uri()
        client = mlflow.tracking.MlflowClient(uri)
        for k, v in tags.items():
            client.set_tag(run_id, k, str(v))
    except Exception as exc:
        log.error("MLflow tagging failed: %s", exc)
