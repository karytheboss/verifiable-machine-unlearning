"""SQLAlchemy schema for requests, lineage, versions, evidence and audit."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum as SAEnum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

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


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def enum_column(enum_type: type[Any]) -> SAEnum:
    return SAEnum(
        enum_type,
        native_enum=False,
        validate_strings=True,
        values_callable=lambda members: [member.value for member in members],
    )


class Base(DeclarativeBase):
    pass


class Artist(Base):
    __tablename__ = "artists"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    slug: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    wikiart_label: Mapped[str | None] = mapped_column(String(200), unique=True)
    aliases: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    included: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class Artwork(Base):
    __tablename__ = "artworks"
    __table_args__ = (
        UniqueConstraint(
            "source_dataset", "source_revision", "source_row_id", name="uq_artwork_source_row"
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    artist_id: Mapped[str] = mapped_column(ForeignKey("artists.id"), nullable=False, index=True)
    source_dataset: Mapped[str] = mapped_column(String(200), nullable=False)
    source_revision: Mapped[str] = mapped_column(String(100), nullable=False)
    source_row_id: Mapped[str] = mapped_column(String(200), nullable=False)
    original_sha256: Mapped[str | None] = mapped_column(String(64))
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    source_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source_repository: Mapped[str] = mapped_column(String(200), nullable=False)
    source_revision: Mapped[str] = mapped_column(String(100), nullable=False)
    manifest_sha256: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    preprocessing_config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="candidate", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class DatasetVersionArtwork(Base):
    __tablename__ = "dataset_version_artworks"

    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.id"), primary_key=True
    )
    artwork_id: Mapped[str] = mapped_column(ForeignKey("artworks.id"), primary_key=True)
    split: Mapped[str] = mapped_column(String(30), nullable=False)
    caption: Mapped[str] = mapped_column(Text, nullable=False)
    processed_sha256: Mapped[str] = mapped_column(String(64), nullable=False)


class DatasetVersionExclusion(Base):
    """Artists omitted from a derived dataset, without mutating its parent."""

    __tablename__ = "dataset_version_exclusions"

    dataset_version_id: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id"), primary_key=True)
    artist_id: Mapped[str] = mapped_column(ForeignKey("artists.id"), primary_key=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), nullable=False)


class DatasetVersionDerivation(Base):
    """Explicit n+1 parent link for modular dataset-exclusion versions."""

    __tablename__ = "dataset_version_derivations"

    child_dataset_version_id: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id"), primary_key=True)
    parent_dataset_version_id: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id"), nullable=False)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), nullable=False)


class RemovalRequest(Base):
    __tablename__ = "requests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    kind: Mapped[RequestKind] = mapped_column(enum_column(RequestKind), nullable=False)
    status: Mapped[RequestStatus] = mapped_column(
        enum_column(RequestStatus), default=RequestStatus.SUBMITTED, nullable=False
    )
    submitted_by: Mapped[str] = mapped_column(String(200), nullable=False)
    simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text)
    before_revoked_set_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    desired_revoked_set_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class RequestArtist(Base):
    __tablename__ = "request_artists"

    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), primary_key=True)
    artist_id: Mapped[str] = mapped_column(ForeignKey("artists.id"), primary_key=True)
    requested_state: Mapped[ConsentState] = mapped_column(enum_column(ConsentState), nullable=False)


class ConsentStatus(Base):
    __tablename__ = "consent_status"
    __table_args__ = (
        Index(
            "uq_consent_current_artist",
            "artist_id",
            unique=True,
            sqlite_where=text("effective_to IS NULL"),
            postgresql_where=text("effective_to IS NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    artist_id: Mapped[str] = mapped_column(ForeignKey("artists.id"), nullable=False, index=True)
    state: Mapped[ConsentState] = mapped_column(enum_column(ConsentState), nullable=False)
    request_id: Mapped[str | None] = mapped_column(ForeignKey("requests.id"))
    actor: Mapped[str] = mapped_column(String(200), nullable=False)
    effective_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    effective_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    kind: Mapped[TrainingRunKind] = mapped_column(enum_column(TrainingRunKind), nullable=False)
    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.id"), nullable=False
    )
    base_model_name: Mapped[str] = mapped_column(String(200), nullable=False)
    base_model_revision: Mapped[str] = mapped_column(String(100), nullable=False)
    config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    excluded_set_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(100))
    adapter_artifact_id: Mapped[str | None] = mapped_column(ForeignKey("artifacts.id"))
    compute: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class TrainingRunExclusion(Base):
    __tablename__ = "training_run_exclusions"

    training_run_id: Mapped[str] = mapped_column(ForeignKey("training_runs.id"), primary_key=True)
    artist_id: Mapped[str] = mapped_column(ForeignKey("artists.id"), primary_key=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint(
            "original_model_version_id",
            "revoked_set_hash",
            "method",
            "method_config_sha256",
            name="uq_model_version_cache_key",
        ),
        Index(
            "uq_active_model_per_deployment",
            "deployment_name",
            unique=True,
            sqlite_where=text("status = 'active'"),
            postgresql_where=text("status = 'active'"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    training_run_id: Mapped[str] = mapped_column(ForeignKey("training_runs.id"), nullable=False)
    original_model_version_id: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id"))
    revoked_set_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    method: Mapped[str] = mapped_column(String(50), nullable=False)
    method_config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    delta_artifact_id: Mapped[str | None] = mapped_column(ForeignKey("artifacts.id"))
    status: Mapped[ModelStatus] = mapped_column(
        enum_column(ModelStatus), default=ModelStatus.CANDIDATE, nullable=False
    )
    deployment_name: Mapped[str] = mapped_column(String(100), default="default", nullable=False)
    verification_level: Mapped[VerificationLevel | None] = mapped_column(
        enum_column(VerificationLevel)
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ModelVersionRevocation(Base):
    __tablename__ = "model_version_revocations"

    model_version_id: Mapped[str] = mapped_column(
        ForeignKey("model_versions.id"), primary_key=True
    )
    artist_id: Mapped[str] = mapped_column(ForeignKey("artists.id"), primary_key=True)


class Operation(Base):
    __tablename__ = "operations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), nullable=False, index=True)
    kind: Mapped[OperationKind] = mapped_column(enum_column(OperationKind), nullable=False)
    status: Mapped[OperationStatus] = mapped_column(
        enum_column(OperationStatus), default=OperationStatus.PENDING, nullable=False
    )
    attempt: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    input_model_version_id: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id"))
    output_model_version_id: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id"))
    config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    resume_state: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Evaluation(Base):
    __tablename__ = "evaluations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    operation_id: Mapped[str] = mapped_column(ForeignKey("operations.id"), nullable=False)
    original_model_version_id: Mapped[str] = mapped_column(
        ForeignKey("model_versions.id"), nullable=False
    )
    candidate_model_version_id: Mapped[str] = mapped_column(
        ForeignKey("model_versions.id"), nullable=False
    )
    reference_model_version_id: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id"))
    verification_level: Mapped[VerificationLevel] = mapped_column(
        enum_column(VerificationLevel), nullable=False
    )
    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.id"), nullable=False
    )
    config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[OperationStatus] = mapped_column(enum_column(OperationStatus), nullable=False)
    metrics_artifact_id: Mapped[str | None] = mapped_column(ForeignKey("artifacts.id"))
    summary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class EvaluationMetric(Base):
    __tablename__ = "evaluation_metrics"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    evaluation_id: Mapped[str] = mapped_column(
        ForeignKey("evaluations.id"), nullable=False, index=True
    )
    metric_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_role: Mapped[str] = mapped_column(String(30), nullable=False)
    scope: Mapped[str] = mapped_column(String(50), nullable=False)
    artist_id: Mapped[str | None] = mapped_column(ForeignKey("artists.id"))
    value: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str | None] = mapped_column(String(30))
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    uncertainty: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class GenerationLog(Base):
    __tablename__ = "generation_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model_version_id: Mapped[str] = mapped_column(
        ForeignKey("model_versions.id"), nullable=False, index=True
    )
    evaluation_id: Mapped[str | None] = mapped_column(ForeignKey("evaluations.id"))
    artist_id: Mapped[str | None] = mapped_column(ForeignKey("artists.id"))
    mode: Mapped[str] = mapped_column(String(20), nullable=False)
    prompt_template_id: Mapped[str | None] = mapped_column(String(100))
    prompt_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    input_content_sha256: Mapped[str | None] = mapped_column(String(64))
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    parameters: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    output_artifact_id: Mapped[str | None] = mapped_column(ForeignKey("artifacts.id"))
    persisted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class HumanReview(Base):
    __tablename__ = "human_reviews"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), nullable=False)
    model_version_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"), nullable=False)
    evaluation_id: Mapped[str] = mapped_column(ForeignKey("evaluations.id"), nullable=False)
    reviewer: Mapped[str] = mapped_column(String(200), nullable=False)
    decision: Mapped[ReviewDecision] = mapped_column(enum_column(ReviewDecision), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    __table_args__ = (UniqueConstraint("sequence", name="uq_audit_sequence"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    request_id: Mapped[str | None] = mapped_column(ForeignKey("requests.id"), index=True)
    event_type: Mapped[str] = mapped_column(String(100), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(100), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(100), nullable=False)
    actor: Mapped[str] = mapped_column(String(200), nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    previous_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    event_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)


class Artifact(Base):
    __tablename__ = "artifacts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    kind: Mapped[str] = mapped_column(String(50), nullable=False)
    uri: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    media_type: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class CreatorAdapterArtifact(Base):
    """One independently trained creator adapter; escrow is not an active route."""

    __tablename__ = "creator_adapter_artifacts"

    artifact_id: Mapped[str] = mapped_column(ForeignKey("artifacts.id"), primary_key=True)
    artist_id: Mapped[str] = mapped_column(ForeignKey("artists.id"), nullable=False)
    training_run_id: Mapped[str] = mapped_column(ForeignKey("training_runs.id"), nullable=False)
    pseudonymous_token: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    escrow_uri: Mapped[str | None] = mapped_column(Text)


class ModelVersionAdapter(Base):
    """Only rows here are eligible for serving in a particular model version."""

    __tablename__ = "model_version_adapters"

    model_version_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"), primary_key=True)
    artist_id: Mapped[str] = mapped_column(ForeignKey("artists.id"), primary_key=True)
    adapter_artifact_id: Mapped[str] = mapped_column(ForeignKey("creator_adapter_artifacts.artifact_id"), nullable=False)


class LineageEdge(Base):
    __tablename__ = "lineage_edges"
    __table_args__ = (
        UniqueConstraint(
            "source_type",
            "source_id",
            "relation",
            "target_type",
            "target_id",
            name="uq_lineage_edge",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)
    source_id: Mapped[str] = mapped_column(String(100), nullable=False)
    relation: Mapped[str] = mapped_column(String(50), nullable=False)
    target_type: Mapped[str] = mapped_column(String(50), nullable=False)
    target_id: Mapped[str] = mapped_column(String(100), nullable=False)
    audit_event_id: Mapped[str | None] = mapped_column(ForeignKey("audit_events.id"))


class ModelActivation(Base):
    __tablename__ = "model_activations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    deployment_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    model_version_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"), nullable=False)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), nullable=False)
    activated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    deactivated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

