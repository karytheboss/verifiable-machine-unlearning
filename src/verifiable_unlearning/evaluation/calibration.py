"""Small-sample paired diagnostics; never a standalone forgetting verdict."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    """Cosine for two finite, nonzero feature vectors."""
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Embedding shapes and finite values must match")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        raise ValueError("Zero feature vector")
    return float(np.dot(a, b) / denom)


def paired_diagnostics(
    *,
    input_clip: np.ndarray,
    input_dino: np.ndarray,
    target_text: np.ndarray,
    neutral_text: np.ndarray,
    image_clip: Mapping[str, np.ndarray],
    image_dino: Mapping[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Report raw style margin and content similarity for aligned variants.

    One image per cell yields no confidence interval or statistical conclusion.
    Higher target-style margin is not necessarily better image quality.
    """
    if set(image_clip) != set(image_dino) or not image_clip:
        raise ValueError("CLIP and DINO variants must be identical and nonempty")
    result = {}
    for name in sorted(image_clip):
        clip = image_clip[name]
        result[name] = {
            "clip_target_style_cosine": cosine(clip, target_text),
            "clip_neutral_style_cosine": cosine(clip, neutral_text),
            "clip_content_cosine": cosine(clip, input_clip),
            "dino_content_cosine": cosine(image_dino[name], input_dino),
        }
        result[name]["clip_target_style_margin"] = (
            result[name]["clip_target_style_cosine"] - result[name]["clip_neutral_style_cosine"]
        )
    return result
