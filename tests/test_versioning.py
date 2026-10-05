from unittest import TestCase

from verifiable_unlearning.domain.enums import RequestKind
from verifiable_unlearning.domain.versioning import (
    VersionKey,
    canonical_artist_set,
    derive_revoked_set,
    revoked_set_hash,
)
from verifiable_unlearning.unlearning.stub import StubUnlearningStrategy


class VersioningTests(TestCase):
    def test_artist_set_is_order_independent_and_deduplicated(self) -> None:
        left = canonical_artist_set(["Monet", "Dali", "monet"])
        right = canonical_artist_set(["dali", "MONET"])
        self.assertEqual(left, ("dali", "monet"))
        self.assertEqual(left, right)
        self.assertEqual(revoked_set_hash(left), revoked_set_hash(right))

    def test_regrant_removes_only_requested_artist(self) -> None:
        result = derive_revoked_set(
            ["monet", "dali"], ["monet"], RequestKind.REGRANT
        )
        self.assertEqual(result, ("dali",))

    def test_identical_set_reuses_stub_delta(self) -> None:
        service = StubUnlearningStrategy()
        first_key = VersionKey.create(
            original_model_id="original",
            revoked_artists=["monet", "dali"],
            method="uce",
            method_config_hash="abc",
        )
        second_key = VersionKey.create(
            original_model_id="original",
            revoked_artists=["DALI", "MONET", "monet"],
            method="UCE",
            method_config_hash="ABC",
        )
        first = service.apply(first_key)
        second = service.apply(second_key)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(first.delta_sha256, second.delta_sha256)

