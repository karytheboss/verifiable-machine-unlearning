"""CPU-testable request workflow and human-review gate."""

from dataclasses import dataclass

from verifiable_unlearning.domain.enums import (
    ModelStatus,
    RequestKind,
    RequestStatus,
    ReviewDecision,
    VerificationLevel,
)
from verifiable_unlearning.domain.errors import InvalidTransitionError, ReviewRequiredError
from verifiable_unlearning.domain.versioning import derive_revoked_set


@dataclass(slots=True)
class RemovalWorkflow:
    """Small aggregate enforcing the order of a removal operation."""

    request_id: str
    kind: RequestKind
    target_artists: tuple[str, ...]
    before_revoked: tuple[str, ...]
    status: RequestStatus = RequestStatus.SUBMITTED
    candidate_status: ModelStatus | None = None
    verification_level: VerificationLevel | None = None
    review_decision: ReviewDecision | None = None

    @property
    def desired_revoked(self) -> tuple[str, ...]:
        return derive_revoked_set(self.before_revoked, self.target_artists, self.kind)

    def _require(self, expected: RequestStatus) -> None:
        if self.status is not expected:
            raise InvalidTransitionError(
                f"Expected request status {expected.value}, found {self.status.value}"
            )

    def validate(self) -> None:
        self._require(RequestStatus.SUBMITTED)
        if not self.request_id.strip() or not self.target_artists:
            raise ValueError("request_id and target_artists are required")
        self.status = RequestStatus.VALIDATED

    def record_impact_analysis(self) -> None:
        self._require(RequestStatus.VALIDATED)
        self.status = RequestStatus.IMPACT_ANALYZED

    def start_unlearning(self) -> None:
        self._require(RequestStatus.IMPACT_ANALYZED)
        self.status = RequestStatus.UNLEARNING

    def register_candidate(self) -> None:
        self._require(RequestStatus.UNLEARNING)
        self.candidate_status = ModelStatus.CANDIDATE
        self.status = RequestStatus.VERIFYING

    def complete_verification(self, level: VerificationLevel) -> None:
        self._require(RequestStatus.VERIFYING)
        self.verification_level = level
        self.status = RequestStatus.AWAITING_REVIEW

    def review(self, decision: ReviewDecision) -> None:
        self._require(RequestStatus.AWAITING_REVIEW)
        self.review_decision = decision
        if decision is ReviewDecision.APPROVED:
            self.status = RequestStatus.APPROVED
        else:
            self.status = RequestStatus.REJECTED
            self.candidate_status = ModelStatus.REJECTED

    def promote(self) -> None:
        if self.review_decision is not ReviewDecision.APPROVED:
            raise ReviewRequiredError("Human approval is required before promotion")
        self._require(RequestStatus.APPROVED)
        self.candidate_status = ModelStatus.ACTIVE
        self.status = RequestStatus.PROMOTED

