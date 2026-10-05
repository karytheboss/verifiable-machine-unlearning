from unittest import TestCase

from verifiable_unlearning.data.wikiart_audit import (
    ArtistTarget,
    count_artist_values,
    evaluate_targets,
    extract_artist_class_names,
    normalize_label,
)


class WikiArtAuditTests(TestCase):
    def test_normalization_matches_dataset_style_labels(self) -> None:
        self.assertEqual(normalize_label(" Pierre Auguste Renoir "), "pierre-auguste-renoir")
        self.assertEqual(normalize_label("Paul_Cezanne"), "paul-cezanne")

    def test_class_indices_decode_without_image_data(self) -> None:
        counts = count_artist_values([0, 1, 1, 2], ["Claude Monet", "Rembrandt", "Unknown Artist"])
        self.assertEqual(counts["claude-monet"], 1)
        self.assertEqual(counts["rembrandt"], 2)

    def test_targets_report_missing_and_under_quota_labels(self) -> None:
        targets = (
            ArtistTarget("monet", "Claude Monet", ("claude-monet",)),
            ArtistTarget("dali", "Salvador Dali", ("salvador-dali",)),
        )
        result = evaluate_targets({"claude-monet": 140, "salvador-dali": 139}, targets, minimum_metadata_rows=140)
        self.assertTrue(result[0].eligible_for_subset)
        self.assertFalse(result[1].eligible_for_subset)
        self.assertEqual(result[1].matched_labels, ("salvador-dali",))

    def test_class_names_are_extracted_from_dataset_info(self) -> None:
        payload = {"default": {"features": {"artist": {"names": ["Monet", "Dali"]}}}}
        self.assertEqual(extract_artist_class_names(payload), ("Monet", "Dali"))

