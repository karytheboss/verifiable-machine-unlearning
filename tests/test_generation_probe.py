from __future__ import annotations

import unittest

from scripts.generate_probe import model_names, probe_prompt, synthetic_content


class GenerationProbeTests(unittest.TestCase):
    def test_full_and_partial_model_columns(self) -> None:
        self.assertEqual(model_names(True), ("ORIGINAL", "UNLEARNED", "REFERENCE"))
        self.assertEqual(model_names(False), ("ORIGINAL", "UNLEARNED"))

    def test_prompt_is_identical_for_comparison_models(self) -> None:
        self.assertEqual(probe_prompt("Claude Monet"), "a small house beside a tree, rendered like the work of Claude Monet")

    def test_content_fixture_is_reproducible(self) -> None:
        self.assertEqual(synthetic_content(64).tobytes(), synthetic_content(64).tobytes())


if __name__ == "__main__":
    unittest.main()
