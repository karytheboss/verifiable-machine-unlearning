"""Optional MLflow adapter with a safe local fallback."""

from collections.abc import Mapping
from contextlib import AbstractContextManager
import importlib.util
from typing import Any, Protocol


class MLflowUnavailableError(RuntimeError):
    """Raised only when a caller explicitly requests unavailable MLflow support."""


class Tracker(Protocol):
    def log_params(self, params: Mapping[str, Any]) -> None: ...

    def log_metrics(self, metrics: Mapping[str, float], *, step: int | None = None) -> None: ...

    def set_tags(self, tags: Mapping[str, str]) -> None: ...


class NullTracker:
    """No-op tracker used by CPU tests and when experiment tracking is disabled."""

    def log_params(self, params: Mapping[str, Any]) -> None:
        del params

    def log_metrics(self, metrics: Mapping[str, float], *, step: int | None = None) -> None:
        del metrics, step

    def set_tags(self, tags: Mapping[str, str]) -> None:
        del tags


class MLflowTracker:
    """Thin wrapper that imports MLflow lazily and never hides its absence."""

    def __init__(self, tracking_uri: str) -> None:
        if importlib.util.find_spec("mlflow") is None:
            raise MLflowUnavailableError(
                "MLflow is not installed. Install the tracking extra before enabling it."
            )
        import mlflow

        self._mlflow = mlflow
        self._mlflow.set_tracking_uri(tracking_uri)

    def start_run(self, run_name: str) -> AbstractContextManager[Any]:
        return self._mlflow.start_run(run_name=run_name)

    def log_params(self, params: Mapping[str, Any]) -> None:
        self._mlflow.log_params({key: str(value) for key, value in params.items()})

    def log_metrics(self, metrics: Mapping[str, float], *, step: int | None = None) -> None:
        self._mlflow.log_metrics(dict(metrics), step=step)

    def set_tags(self, tags: Mapping[str, str]) -> None:
        self._mlflow.set_tags(dict(tags))

