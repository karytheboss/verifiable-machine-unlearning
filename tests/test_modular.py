"""Exact adapter-set and dataset-manifest checks on CPU."""

from __future__ import annotations

import unittest

from verifiable_unlearning.unlearning.modular import (
    CreatorAdapter, ModularVersion, dataset_without_artists, derive_dataset_revision, verify_revocation,
)


class ModularTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = {
            "claude-monet": CreatorAdapter("claude-monet", "zst03", "a" * 64, "run-monet"),
            "salvador-dali": CreatorAdapter("salvador-dali", "zst04", "b" * 64, "run-dali"),
        }
        self.artworks = {"m1": "claude-monet", "m2": "claude-monet", "d1": "salvador-dali"}

    def test_revoke_preserves_other_adapter_and_regrant_restores_identity(self) -> None:
        _, original_dataset = dataset_without_artists(self.artworks, [])
        kept, revoked_dataset = dataset_without_artists(self.artworks, ["claude-monet"])
        self.assertEqual(kept, ("d1",))
        before = ModularVersion.create(base_model_id="sd15", dataset_version_hash=original_dataset,
                                       granted_artists=self.catalog, catalog=self.catalog)
        after = ModularVersion.create(base_model_id="sd15", dataset_version_hash=revoked_dataset,
                                      granted_artists=["salvador-dali"], catalog=self.catalog)
        self.assertTrue(all(verify_revocation(before, after, "claude-monet", self.catalog).values()))
        self.assertNotEqual(before.version_hash, after.version_hash)
        restored = ModularVersion.create(base_model_id="sd15", dataset_version_hash=original_dataset,
                                         granted_artists=self.catalog, catalog=self.catalog)
        self.assertEqual(restored.version_hash, before.version_hash)

    def test_dataset_revision_links_parent_and_excludes_target(self) -> None:
        parent = dataset_without_artists(self.artworks, [])[1]
        revision = derive_dataset_revision(previous_number=1, previous_hash=parent,
                                           artwork_artist=self.artworks, revoked_artists=["claude-monet"])
        self.assertEqual((revision.number, revision.parent_hash, revision.kept_artworks),
                         (2, parent, ("d1",)))

    def test_changed_retained_hash_fails_exactness(self) -> None:
        before = ModularVersion.create(base_model_id="sd15", dataset_version_hash="d0",
                                       granted_artists=self.catalog, catalog=self.catalog)
        changed = {**self.catalog, "salvador-dali": CreatorAdapter("salvador-dali", "zst04", "c" * 64, "run-2")}
        after = ModularVersion.create(base_model_id="sd15", dataset_version_hash="d1",
                                      granted_artists=["salvador-dali"], catalog=changed)
        self.assertFalse(verify_revocation(before, after, "claude-monet", self.catalog)["retained_adapter_hashes_unchanged"])


if __name__ == "__main__":
    unittest.main()
