from unittest import TestCase

from verifiable_unlearning.domain.enums import ModelStatus, VerificationLevel
from verifiable_unlearning.domain.errors import ReviewRequiredError
from verifiable_unlearning.domain.versioning import VersionKey
from verifiable_unlearning.registry.models import ModelRecord, ModelRegistry


def original_key() -> VersionKey:
    return VersionKey.create(
        original_model_id="original",
        revoked_artists=(),
        method="original",
        method_config_hash="base",
    )


class ModelRegistryTests(TestCase):
    def make_registry(self) -> ModelRegistry:
        return ModelRegistry(
            ModelRecord(
                id="original",
                key=original_key(),
                delta_sha256=None,
                status=ModelStatus.ACTIVE,
            )
        )

    def test_candidate_cache_is_set_based(self) -> None:
        registry = self.make_registry()
        first = VersionKey.create(
            original_model_id="original",
            revoked_artists=("monet", "dali"),
            method="uce",
            method_config_hash="cfg",
        )
        second = VersionKey.create(
            original_model_id="original",
            revoked_artists=("DALI", "MONET"),
            method="UCE",
            method_config_hash="CFG",
        )
        record, cache_hit = registry.register_candidate(
            model_id="candidate-1",
            key=first,
            delta_sha256="delta",
            verification_level=VerificationLevel.FULL,
        )
        cached, second_hit = registry.register_candidate(
            model_id="candidate-2",
            key=second,
            delta_sha256="different",
            verification_level=VerificationLevel.FULL,
        )
        self.assertFalse(cache_hit)
        self.assertTrue(second_hit)
        self.assertEqual(record.id, cached.id)

    def test_promotion_supersedes_previous_active(self) -> None:
        registry = self.make_registry()
        key = VersionKey.create(
            original_model_id="original",
            revoked_artists=("monet",),
            method="uce",
            method_config_hash="cfg",
        )
        candidate, _ = registry.register_candidate(
            model_id="candidate",
            key=key,
            delta_sha256="delta",
            verification_level=VerificationLevel.FULL,
        )
        with self.assertRaises(ReviewRequiredError):
            registry.promote(candidate.id, human_approved=False)
        registry.promote(candidate.id, human_approved=True)
        self.assertEqual(registry.active.id, "candidate")
        self.assertEqual(registry.get("original").status, ModelStatus.SUPERSEDED)

