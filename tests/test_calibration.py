from __future__ import annotations

import unittest

import numpy as np

from verifiable_unlearning.evaluation.calibration import cosine, paired_diagnostics


class CalibrationTests(unittest.TestCase):
    def test_cosine_validates_nonzero_and_finite(self) -> None:
        self.assertAlmostEqual(cosine(np.array([1, 0]), np.array([1, 0])), 1.0)
        with self.assertRaises(ValueError):
            cosine(np.array([0, 0]), np.array([1, 0]))
        with self.assertRaises(ValueError):
            cosine(np.array([float("nan"), 0]), np.array([1, 0]))

    def test_diagnostics_keep_style_and_content_separate(self) -> None:
        result = paired_diagnostics(
            input_clip=np.array([1.0, 0.0]), input_dino=np.array([1.0, 0.0]),
            target_text=np.array([0.0, 1.0]), neutral_text=np.array([1.0, 0.0]),
            image_clip={"ORIGINAL": np.array([0.0, 1.0]), "UNLEARNED": np.array([1.0, 0.0])},
            image_dino={"ORIGINAL": np.array([1.0, 0.0]), "UNLEARNED": np.array([0.0, 1.0])},
        )
        self.assertAlmostEqual(result["ORIGINAL"]["clip_target_style_margin"], 1.0)
        self.assertAlmostEqual(result["UNLEARNED"]["clip_target_style_margin"], -1.0)
        self.assertAlmostEqual(result["ORIGINAL"]["dino_content_cosine"], 1.0)
        self.assertAlmostEqual(result["UNLEARNED"]["dino_content_cosine"], 0.0)


if __name__ == "__main__":
    unittest.main()
