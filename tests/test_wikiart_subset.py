from __future__ import annotations

import unittest

from verifiable_unlearning.data.wikiart_subset import build_caption, split_records


class WikiArtSubsetTests(unittest.TestCase):
    def test_caption_explicitly_names_artist_and_normalizes_metadata(self) -> None:
        caption = build_caption(
            artist="Claude Monet", style="Impressionism", genre="landscape_painting"
        )
        self.assertEqual(caption, "a painting by Claude Monet, Impressionism, landscape painting")

    def test_hash_sort_makes_split_order_independent(self) -> None:
        records = [{"content_sha256": value} for value in ("c", "a", "d", "b")]
        train, heldout = split_records(list(reversed(records)), train_count=2, heldout_count=2)
        self.assertEqual([item["content_sha256"] for item in train], ["a", "b"])
        self.assertEqual([item["content_sha256"] for item in heldout], ["c", "d"])

    def test_split_rejects_underfilled_artist(self) -> None:
        with self.assertRaises(ValueError):
            split_records([{"content_sha256": "only"}], train_count=1, heldout_count=1)


if __name__ == "__main__":
    unittest.main()
