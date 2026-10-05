"""Atomic reviewed promotion of a candidate model version."""

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from verifiable_unlearning.audit.repository import append_audit_event
from verifiable_unlearning.domain.enums import (
    ConsentState,
    ModelStatus,
    RequestKind,
    RequestStatus,
    ReviewDecision,
)
from verifiable_unlearning.domain.errors import ReviewRequiredError
from verifiable_unlearning.persistence.models import (
    ConsentStatus,
    HumanReview,
    ModelActivation,
    ModelVersion,
    RemovalRequest,
    RequestArtist,
)


@dataclass(frozen=True, slots=True)
class PromotionOutcome:
    request_id: str
    model_version_id: str
    superseded_model_version_ids: tuple[str, ...]
    effective_artist_ids: tuple[str, ...]


class PromotionService:
    """Promote only human-approved candidates and make consent effective atomically."""

    def promote(
        self,
        session: Session,
        *,
        request_id: str,
        candidate_model_version_id: str,
        review_id: str,
        actor: str,
    ) -> PromotionOutcome:
        """Persist a promotion, consent updates, activations and audit events as one unit."""
        with session.begin():
            request = session.get(RemovalRequest, request_id)
            candidate = session.get(ModelVersion, candidate_model_version_id)
            review = session.get(HumanReview, review_id)
            if request is None or candidate is None or review is None:
                raise ValueError("Request, candidate model, and human review must exist")
            if request.status is not RequestStatus.APPROVED:
                raise ReviewRequiredError("Request is not approved for promotion")
            if review.request_id != request_id or review.model_version_id != candidate_model_version_id:
                raise ReviewRequiredError("Review does not cover this request and candidate")
            if review.decision is not ReviewDecision.APPROVED:
                raise ReviewRequiredError("Human review did not approve this candidate")
            if candidate.status not in {ModelStatus.CANDIDATE, ModelStatus.SUPERSEDED}:
                raise ValueError(f"Candidate has invalid status: {candidate.status.value}")
            if candidate.verification_level is None:
                raise ReviewRequiredError("Candidate has no verification level")

            now = datetime.now(timezone.utc)
            active_models = session.scalars(
                select(ModelVersion).where(
                    ModelVersion.deployment_name == candidate.deployment_name,
                    ModelVersion.status == ModelStatus.ACTIVE,
                    ModelVersion.id != candidate.id,
                )
            ).all()
            superseded_ids = tuple(model.id for model in active_models)
            for active_model in active_models:
                active_model.status = ModelStatus.SUPERSEDED
            previous_activations = session.scalars(
                select(ModelActivation).where(
                    ModelActivation.deployment_name == candidate.deployment_name,
                    ModelActivation.deactivated_at.is_(None),
                )
            ).all()
            for activation in previous_activations:
                activation.deactivated_at = now

            candidate.status = ModelStatus.ACTIVE
            request.status = RequestStatus.PROMOTED
            session.add(
                ModelActivation(
                    id=str(uuid4()),
                    deployment_name=candidate.deployment_name,
                    model_version_id=candidate.id,
                    request_id=request.id,
                    activated_at=now,
                )
            )

            target_ids = tuple(
                session.scalars(
                    select(RequestArtist.artist_id).where(RequestArtist.request_id == request.id)
                ).all()
            )
            if not target_ids:
                raise ValueError("A request must target at least one artist")
            effective_state = (
                ConsentState.REVOKED
                if request.kind is RequestKind.REVOKE
                else ConsentState.GRANTED
            )
            for artist_id in target_ids:
                current = session.scalar(
                    select(ConsentStatus).where(
                        ConsentStatus.artist_id == artist_id,
                        ConsentStatus.effective_to.is_(None),
                    )
                )
                if current is None:
                    raise ValueError(f"Artist {artist_id} has no current consent state")
                expected_pending = (
                    ConsentState.REVOCATION_PENDING
                    if request.kind is RequestKind.REVOKE
                    else ConsentState.REGRANT_PENDING
                )
                if current.state is not expected_pending or current.request_id != request.id:
                    raise ValueError("Consent state does not belong to this pending request")
                current.effective_to = now
                session.add(
                    ConsentStatus(
                        id=str(uuid4()),
                        artist_id=artist_id,
                        state=effective_state,
                        request_id=request.id,
                        actor=actor,
                        effective_from=now,
                    )
                )
                append_audit_event(
                    session,
                    request_id=request.id,
                    event_type="consent.effective",
                    entity_type="artist",
                    entity_id=artist_id,
                    actor=actor,
                    payload={"state": effective_state.value, "simulated": request.simulated},
                    occurred_at=now,
                )

            append_audit_event(
                session,
                request_id=request.id,
                event_type="model.promoted",
                entity_type="model_version",
                entity_id=candidate.id,
                actor=actor,
                payload={
                    "method": candidate.method,
                    "revoked_set_hash": candidate.revoked_set_hash,
                    "verification_level": candidate.verification_level.value,
                    "superseded_model_version_ids": list(superseded_ids),
                },
                occurred_at=now,
            )
        return PromotionOutcome(
            request_id=request_id,
            model_version_id=candidate_model_version_id,
            superseded_model_version_ids=superseded_ids,
            effective_artist_ids=target_ids,
        )

