from unittest import TestCase

from sqlalchemy import select
from sqlalchemy.orm import Session

from verifiable_unlearning.audit.repository import verify_persisted_chain
from verifiable_unlearning.domain.enums import (
    ConsentState,
    ModelStatus,
    OperationKind,
    OperationStatus,
    RequestKind,
    RequestStatus,
    ReviewDecision,
    TrainingRunKind,
    VerificationLevel,
)
from verifiable_unlearning.domain.errors import ReviewRequiredError
from verifiable_unlearning.persistence import create_schema, make_engine
from verifiable_unlearning.persistence.models import (
    Artist,
    ConsentStatus,
    DatasetVersion,
    Evaluation,
    HumanReview,
    ModelActivation,
    ModelVersion,
    Operation,
    RemovalRequest,
    RequestArtist,
    TrainingRun,
)
from verifiable_unlearning.review.promotion import PromotionService


class PromotionServiceTests(TestCase):
    def setUp(self) -> None:
        self.engine = make_engine("sqlite+pysqlite:///:memory:")
        create_schema(self.engine)

    def _seed(self, session: Session, *, review_decision: ReviewDecision) -> None:
        session.add_all(
            [
                Artist(
                    id="artist-monet",
                    slug="claude-monet",
                    canonical_name="Claude Monet",
                    wikiart_label="Claude Monet",
                    aliases=[],
                    included=True,
                ),
                DatasetVersion(
                    id="dataset-1",
                    source_repository="huggan/wikiart",
                    source_revision="test-revision",
                    manifest_sha256="a" * 64,
                    preprocessing_config_sha256="b" * 64,
                ),
                TrainingRun(
                    id="run-original",
                    kind=TrainingRunKind.ORIGINAL,
                    dataset_version_id="dataset-1",
                    base_model_name="runwayml/stable-diffusion-v1-5",
                    base_model_revision="test",
                    config_sha256="c" * 64,
                    seed=42,
                    excluded_set_hash="d" * 64,
                    status="completed",
                ),
                RemovalRequest(
                    id="request-1",
                    kind=RequestKind.REVOKE,
                    status=RequestStatus.APPROVED,
                    submitted_by="creator",
                    simulated=True,
                    before_revoked_set_hash="e" * 64,
                    desired_revoked_set_hash="f" * 64,
                ),
            ]
        )
        session.flush()
        session.add_all(
            [
                ModelVersion(
                    id="model-original",
                    training_run_id="run-original",
                    original_model_version_id=None,
                    revoked_set_hash="e" * 64,
                    method="original",
                    method_config_sha256="c" * 64,
                    status=ModelStatus.ACTIVE,
                    deployment_name="demo",
                ),
                ModelVersion(
                    id="model-candidate",
                    training_run_id="run-original",
                    original_model_version_id="model-original",
                    revoked_set_hash="f" * 64,
                    method="uce",
                    method_config_sha256="g" * 64,
                    status=ModelStatus.CANDIDATE,
                    deployment_name="demo",
                    verification_level=VerificationLevel.FULL,
                ),
                RequestArtist(
                    request_id="request-1",
                    artist_id="artist-monet",
                    requested_state=ConsentState.REVOCATION_PENDING,
                ),
                ConsentStatus(
                    id="consent-pending",
                    artist_id="artist-monet",
                    state=ConsentState.REVOCATION_PENDING,
                    request_id="request-1",
                    actor="creator",
                ),
                Operation(
                    id="operation-verify",
                    request_id="request-1",
                    kind=OperationKind.VERIFICATION,
                    status=OperationStatus.SUCCEEDED,
                    input_model_version_id="model-original",
                    output_model_version_id="model-candidate",
                    config_sha256="h" * 64,
                ),
            ]
        )
        session.flush()
        session.add(
            Evaluation(
                id="evaluation-1",
                operation_id="operation-verify",
                original_model_version_id="model-original",
                candidate_model_version_id="model-candidate",
                reference_model_version_id=None,
                verification_level=VerificationLevel.FULL,
                dataset_version_id="dataset-1",
                config_sha256="i" * 64,
                status=OperationStatus.SUCCEEDED,
            )
        )
        session.flush()
        session.add(
            HumanReview(
                id="review-1",
                request_id="request-1",
                model_version_id="model-candidate",
                evaluation_id="evaluation-1",
                reviewer="reviewer",
                decision=review_decision,
            )
        )

    def test_promotion_updates_model_consent_and_audit_together(self) -> None:
        with Session(self.engine) as session:
            self._seed(session, review_decision=ReviewDecision.APPROVED)
            session.commit()
            outcome = PromotionService().promote(
                session,
                request_id="request-1",
                candidate_model_version_id="model-candidate",
                review_id="review-1",
                actor="reviewer",
            )

            self.assertEqual(outcome.superseded_model_version_ids, ("model-original",))
            self.assertEqual(session.get(ModelVersion, "model-original").status, ModelStatus.SUPERSEDED)
            self.assertEqual(session.get(ModelVersion, "model-candidate").status, ModelStatus.ACTIVE)
            self.assertEqual(session.get(RemovalRequest, "request-1").status, RequestStatus.PROMOTED)
            current_consent = session.scalar(
                select(ConsentStatus).where(
                    ConsentStatus.artist_id == "artist-monet",
                    ConsentStatus.effective_to.is_(None),
                )
            )
            self.assertIsNotNone(current_consent)
            self.assertEqual(current_consent.state, ConsentState.REVOKED)
            self.assertEqual(len(session.scalars(select(ModelActivation)).all()), 1)
            self.assertTrue(verify_persisted_chain(session))

    def test_rejected_review_rolls_back_every_promotion_change(self) -> None:
        with Session(self.engine) as session:
            self._seed(session, review_decision=ReviewDecision.REJECTED)
            session.commit()
            with self.assertRaises(ReviewRequiredError):
                PromotionService().promote(
                    session,
                    request_id="request-1",
                    candidate_model_version_id="model-candidate",
                    review_id="review-1",
                    actor="reviewer",
                )
            session.expire_all()
            self.assertEqual(session.get(ModelVersion, "model-candidate").status, ModelStatus.CANDIDATE)
            self.assertEqual(session.get(RemovalRequest, "request-1").status, RequestStatus.APPROVED)
            self.assertEqual(
                session.get(ConsentStatus, "consent-pending").state,
                ConsentState.REVOCATION_PENDING,
            )
            self.assertEqual(len(session.scalars(select(ModelActivation)).all()), 0)

