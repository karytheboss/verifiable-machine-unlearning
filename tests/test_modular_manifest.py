from __future__ import annotations

import unittest

from scripts.prepare_modular_manifest import derive


class ManifestTests(unittest.TestCase):
    def test_pseudonymous_train_rows_omit_artist_and_style(self) -> None:
        records = [{"artist_id": "claude-monet", "split": "artist_train",
                    "content_sha256": f"{i:064x}", "image_sha256": "a" * 64,
                    "image_path": f"images/{i}.jpg", "genre": "landscape",
                    "artist": "Claude Monet", "style": "Impressionism",
                    "caption": "a painting by Claude Monet, Impressionism"}
                   for i in range(100)]
        result = derive(records, artist_id="claude-monet", token="zst03",
                        display_names=["Claude Monet"])
        self.assertEqual(len(result), 100)
        self.assertEqual(result[0]["caption"], "a painting in the style of zst03, landscape")
        self.assertNotIn("style", result[0])
        self.assertNotIn("artist", result[0])
        self.assertNotIn("Claude Monet", str(result))


if __name__ == "__main__":
    unittest.main()
