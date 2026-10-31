from __future__ import annotations

import unittest

from verifiable_unlearning.evaluation.artist_probe import (
    choose_probe,
    neighbour_pair_confusions,
    probe_passes,
)


class ArtistProbeTests(unittest.TestCase):
    def test_bidirectional_neighbour_confusion(self) -> None:
        values = neighbour_pair_confusions(["a", "b"], [[0.7, 0.3], [0.1, 0.9]], ["a", "b"])
        self.assertAlmostEqual(values["a|b"], 0.2)

    def test_threshold_requires_global_target_and_neighbour_quality(self) -> None:
        base = dict(
            macro_f1=0.60, recalls={"a": 0.55, "b": 0.70}, full_artists=["a", "b"],
            pair_confusions={"a|b": 0.20}, macro_f1_min=0.55,
            full_artist_recall_min=0.50, neighbour_pair_confusion_max=0.30,
        )
        self.assertTrue(probe_passes(**base))
        self.assertFalse(probe_passes(**{**base, "macro_f1": 0.54}))
        self.assertFalse(probe_passes(**{**base, "pair_confusions": {"a|b": 0.31}}))

    def test_selects_best_passing_probe_or_recommends_swap(self) -> None:
        selected, swap = choose_probe({"clip": {"passes_threshold": True, "macro_f1": 0.6}, "dino": {"passes_threshold": True, "macro_f1": 0.7}})
        self.assertEqual((selected, swap), ("dino", False))
        self.assertEqual(choose_probe({"clip": {"passes_threshold": False, "macro_f1": 0.4}}), (None, True))


if __name__ == "__main__":
    unittest.main()
