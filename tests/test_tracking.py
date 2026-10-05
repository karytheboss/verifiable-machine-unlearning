from unittest import TestCase

from verifiable_unlearning.tracking.mlflow_adapter import (
    MLflowTracker,
    MLflowUnavailableError,
    NullTracker,
)


class TrackingTests(TestCase):
    def test_null_tracker_is_safe_without_mlflow(self) -> None:
        tracker = NullTracker()
        tracker.log_params({"seed": 42})
        tracker.log_metrics({"kid": 0.1}, step=1)
        tracker.set_tags({"mode": "cpu-test"})

    def test_explicit_mlflow_request_reports_missing_dependency(self) -> None:
        with self.assertRaises(MLflowUnavailableError):
            MLflowTracker("file:./mlruns")

