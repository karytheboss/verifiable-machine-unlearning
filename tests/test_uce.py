from __future__ import annotations

import unittest

import torch

from verifiable_unlearning.unlearning.uce import (
    edit_prompt_pairs,
    heldout_style_prompts,
    preservation_prompts,
    uce_weight_delta,
)
from scripts.build_uce_deltas import planned_sets


class UceTests(unittest.TestCase):
    def test_edit_moves_target_while_preserving_orthogonal_concept(self) -> None:
        original = torch.eye(2, dtype=torch.float64)
        edited_concept = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        neutral_guide = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        preserve = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        delta = uce_weight_delta(
            original, edited_concept, neutral_guide, preserve,
            regularization=1e-5,
        )
        updated = original + delta
        torch.testing.assert_close(updated @ edited_concept.T, neutral_guide.T, atol=2e-5, rtol=0)
        torch.testing.assert_close(updated @ preserve.T, original @ preserve.T, atol=2e-5, rtol=0)

    def test_no_edit_is_exact_with_preservation_only(self) -> None:
        # The target and guide agree, so the optimum is the ORIGINAL weight.
        original = torch.tensor([[2.0, -1.0], [0.5, 3.0]], dtype=torch.float64)
        same = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        preserve = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        delta = uce_weight_delta(original, same, same, preserve)
        torch.testing.assert_close(delta, torch.zeros_like(original), atol=1e-12, rtol=0)

    def test_prompts_keep_evaluation_phrasings_out_of_edit_set(self) -> None:
        edited = edit_prompt_pairs(["Claude Monet"])
        retained = preservation_prompts(["Pierre-Auguste Renoir"])
        heldout = heldout_style_prompts("Claude Monet")
        self.assertEqual(len(edited), 5)
        self.assertEqual(len(retained), 3)
        self.assertFalse(set(heldout) & {prompt for prompt, _ in edited})

    def test_context_preservation_is_configurable_and_deduplicated(self) -> None:
        prompts = preservation_prompts(
            ["Claude Monet"],
            context_templates=["a landscape painting by {artist}", "a landscape painting by {artist}"],
        )
        self.assertEqual(len(prompts), 4)
        self.assertIn("a landscape painting by Claude Monet", prompts)
        with self.assertRaises(ValueError):
            preservation_prompts(["Claude Monet"], context_templates=["a generic landscape"])

    def test_planned_sets_are_deterministic_and_validate_ids(self) -> None:
        self.assertEqual(planned_sets(["a", "b"], [["b", "a"], ["a", "b"]]), [("a",), ("b",), ("a", "b")])
        with self.assertRaises(ValueError):
            planned_sets(["a", "b"], [["missing"]])


if __name__ == "__main__":
    unittest.main()
