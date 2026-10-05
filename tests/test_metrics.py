from unittest import TestCase

import numpy as np

from verifiable_unlearning.evaluation.metrics import (
    frechet_distance,
    kernel_inception_distance,
    mean_cosine_similarity,
    membership_attack_auc,
)


class MetricTests(TestCase):
    def test_identical_features_have_zero_fid(self) -> None:
        features = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        result = frechet_distance(features, features)
        self.assertAlmostEqual(result.value, 0.0, places=8)
        self.assertEqual(result.sample_count, 3)

    def test_kid_is_repeatable_for_fixed_seed(self) -> None:
        left = np.arange(40, dtype=float).reshape(10, 4)
        right = left + 0.1
        first = kernel_inception_distance(left, right, subset_size=5, subsets=4, seed=7)
        second = kernel_inception_distance(left, right, subset_size=5, subsets=4, seed=7)
        self.assertEqual(first, second)

    def test_membership_auc_uses_lower_loss_as_member_score(self) -> None:
        result = membership_attack_auc(
            np.array([0.1, 0.2, 0.3]), np.array([0.8, 0.9, 1.0])
        )
        self.assertEqual(result.value, 1.0)
        self.assertEqual(result.sample_count, 6)

    def test_content_similarity_is_paired(self) -> None:
        embeddings = np.array([[1.0, 0.0], [0.0, 1.0]])
        result = mean_cosine_similarity(embeddings, embeddings)
        self.assertEqual(result.value, 1.0)
        self.assertEqual(result.sample_count, 2)

