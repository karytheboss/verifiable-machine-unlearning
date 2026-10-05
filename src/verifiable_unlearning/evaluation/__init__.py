"""Verification interfaces and CPU-safe metric helpers."""

from .metrics import (
    MetricResult,
    frechet_distance,
    kernel_inception_distance,
    mean_cosine_similarity,
    membership_attack_auc,
)
from .stub import StubEvaluationResult, StubEvaluator

__all__ = [
    "MetricResult",
    "StubEvaluationResult",
    "StubEvaluator",
    "frechet_distance",
    "kernel_inception_distance",
    "mean_cosine_similarity",
    "membership_attack_auc",
]
