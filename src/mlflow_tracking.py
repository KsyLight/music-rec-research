import contextlib
import os
from typing import Any, Dict, Iterator, Optional


_mlflow_ready: Optional[bool] = None


def is_mlflow_enabled() -> bool:
    return os.getenv("MLFLOW_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")


def _init_mlflow() -> Any:
    global _mlflow_ready
    if not is_mlflow_enabled():
        return None
    if _mlflow_ready is False:
        return None
    try:
        import mlflow

        if _mlflow_ready is None:
            uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000").strip()
            exp_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "music-rec-llm").strip()
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(exp_name)
            _mlflow_ready = True
        return mlflow
    except Exception:
        _mlflow_ready = False
        return None


@contextlib.contextmanager
def mlflow_span(
    name: str,
    span_type: str = "CHAIN",
    inputs: Optional[Dict[str, Any]] = None,
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[Any]:
    """Context manager that emits an MLflow trace span when MLFLOW_ENABLED=true, otherwise no-op."""
    mlflow = _init_mlflow()
    if mlflow is None:
        yield None
        return

    try:
        with mlflow.start_span(name=name, span_type=span_type) as span:
            if inputs is not None:
                span.set_inputs(inputs)
            if attributes:
                span.set_attributes(attributes)
            yield span
    except Exception:
        yield None


def log_eval_run(
    run_name: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    tags: Optional[Dict[str, str]] = None,
) -> None:
    """Log an offline evaluation run (metrics + params) to MLflow if enabled."""
    mlflow = _init_mlflow()
    if mlflow is None:
        return
    try:
        with mlflow.start_run(run_name=run_name):
            if tags:
                mlflow.set_tags(tags)
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
    except Exception:
        pass
