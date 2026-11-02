"""CPU metric primitives with deterministic sampling and explicit sample sizes."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import sqrtm


FloatArray = NDArray[np.floating]


@dataclass(frozen=True, slots=True)
class MetricResult:
    value: float
    sample_count: int
    uncertainty: float | None = None


def _as_feature_matrix(features: FloatArray) -> NDArray[np.float64]:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] == 0:
        raise ValueError("Features must be a 2D array with at least two samples")
    if not np.isfinite(matrix).all():
        raise ValueError("Features contain non-finite values")
    return matrix


def mean_cosine_similarity(left: FloatArray, right: FloatArray) -> MetricResult:
    """Mean paired cosine similarity, suitable for img2img content retention."""
    left_matrix = np.asarray(left, dtype=np.float64)
    right_matrix = np.asarray(right, dtype=np.float64)
    if left_matrix.shape != right_matrix.shape or left_matrix.ndim != 2:
        raise ValueError("Paired embeddings must have identical 2D shapes")
    if not left_matrix.size or not np.isfinite(left_matrix).all() or not np.isfinite(right_matrix).all():
        raise ValueError("Paired embeddings must be nonempty and finite")
    left_norm = np.linalg.norm(left_matrix, axis=1)
    right_norm = np.linalg.norm(right_matrix, axis=1)
    if np.any(left_norm == 0) or np.any(right_norm == 0):
        raise ValueError("Cosine similarity is undefined for zero vectors")
    values = np.sum(left_matrix * right_matrix, axis=1) / (left_norm * right_norm)
    return MetricResult(float(np.mean(values)), len(values), float(np.std(values, ddof=1)) if len(values) > 1 else None)


def frechet_distance(real_features: FloatArray, generated_features: FloatArray) -> MetricResult:
    """Compute sample FID from precomputed features; callers must report its noise."""
    real = _as_feature_matrix(real_features)
    generated = _as_feature_matrix(generated_features)
    if real.shape[1] != generated.shape[1]:
        raise ValueError("Feature dimensions must match")
    mean_delta = np.mean(real, axis=0) - np.mean(generated, axis=0)
    covariance_real = np.atleast_2d(np.cov(real, rowvar=False))
    covariance_generated = np.atleast_2d(np.cov(generated, rowvar=False))
    covariance_mean = sqrtm(covariance_real @ covariance_generated)
    if np.iscomplexobj(covariance_mean):
        if not np.allclose(covariance_mean.imag, 0, atol=1e-6):
            raise ValueError("FID covariance square root has a significant imaginary component")
        covariance_mean = covariance_mean.real
    value = mean_delta @ mean_delta + np.trace(
        covariance_real + covariance_generated - 2 * covariance_mean
    )
    return MetricResult(float(max(value, 0.0)), min(len(real), len(generated)))


def _polynomial_kernel(left: NDArray[np.float64], right: NDArray[np.float64]) -> NDArray[np.float64]:
    return (left @ right.T / left.shape[1] + 1.0) ** 3


def _unbiased_mmd2(left: NDArray[np.float64], right: NDArray[np.float64]) -> float:
    left_kernel = _polynomial_kernel(left, left)
    right_kernel = _polynomial_kernel(right, right)
    cross_kernel = _polynomial_kernel(left, right)
    left_term = (left_kernel.sum() - np.trace(left_kernel)) / (len(left) * (len(left) - 1))
    right_term = (right_kernel.sum() - np.trace(right_kernel)) / (
        len(right) * (len(right) - 1)
    )
    return float(left_term + right_term - 2.0 * cross_kernel.mean())


def kernel_inception_distance(
    real_features: FloatArray,
    generated_features: FloatArray,
    *,
    subset_size: int | None = None,
    subsets: int = 50,
    seed: int = 42,
) -> MetricResult:
    """Compute KID from feature arrays using repeatable random subsets."""
    real = _as_feature_matrix(real_features)
    generated = _as_feature_matrix(generated_features)
    if real.shape[1] != generated.shape[1]:
        raise ValueError("Feature dimensions must match")
    size = min(len(real), len(generated)) if subset_size is None else subset_size
    if size < 2 or size > min(len(real), len(generated)):
        raise ValueError("subset_size must be between 2 and the smaller sample count")
    if subsets < 1:
        raise ValueError("subsets must be positive")
    generator = np.random.default_rng(seed)
    values = []
    for _ in range(subsets):
        left = real[generator.choice(len(real), size=size, replace=False)]
        right = generated[generator.choice(len(generated), size=size, replace=False)]
        values.append(_unbiased_mmd2(left, right))
    return MetricResult(float(np.mean(values)), size, float(np.std(values, ddof=1)) if subsets > 1 else 0.0)


def membership_attack_auc(train_losses: FloatArray, heldout_losses: FloatArray) -> MetricResult:
    """Loss-threshold membership AUC where lower denoising loss implies membership."""
    train = np.asarray(train_losses, dtype=np.float64).reshape(-1)
    heldout = np.asarray(heldout_losses, dtype=np.float64).reshape(-1)
    if len(train) == 0 or len(heldout) == 0:
        raise ValueError("Both train and held-out losses are required")
    if not np.isfinite(train).all() or not np.isfinite(heldout).all():
        raise ValueError("Losses contain non-finite values")
    comparisons = train[:, None] < heldout[None, :]
    ties = train[:, None] == heldout[None, :]
    auc = comparisons.mean() + 0.5 * ties.mean()
    return MetricResult(float(auc), len(train) + len(heldout))

