"""Enumerations shared by the domain and persistence layers."""

from enum import StrEnum


class RequestKind(StrEnum):
    REVOKE = "revoke"
    REGRANT = "regrant"


class RequestStatus(StrEnum):
    SUBMITTED = "submitted"
    VALIDATED = "validated"
    IMPACT_ANALYZED = "impact_analyzed"
    UNLEARNING = "unlearning"
    VERIFYING = "verifying"
    AWAITING_REVIEW = "awaiting_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    PROMOTED = "promoted"
    FAILED = "failed"


class ConsentState(StrEnum):
    GRANTED = "granted"
    REVOCATION_PENDING = "revocation_pending"
    REVOKED = "revoked"
    REGRANT_PENDING = "regrant_pending"


class ModelStatus(StrEnum):
    CANDIDATE = "candidate"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    REJECTED = "rejected"


class OperationKind(StrEnum):
    IMPACT_ANALYSIS = "impact_analysis"
    UNLEARNING = "unlearning"
    VERIFICATION = "verification"
    REVIEW = "review"
    PROMOTION = "promotion"


class OperationStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class VerificationLevel(StrEnum):
    FULL = "full"
    PARTIAL = "partial"


class ReviewDecision(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"


class TrainingRunKind(StrEnum):
    ORIGINAL = "original"
    REFERENCE = "reference"

