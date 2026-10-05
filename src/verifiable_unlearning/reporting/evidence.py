"""Deterministic JSON and Markdown evidence records."""

from dataclasses import asdict, dataclass
from datetime import datetime
import json

from verifiable_unlearning.domain.enums import ReviewDecision, VerificationLevel


@dataclass(frozen=True, slots=True)
class MetricEvidence:
    name: str
    value: float | None
    sample_count: int
    unit: str | None = None
    note: str | None = None


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    request_id: str
    revoked_artists: tuple[str, ...]
    targeted_artwork_ids: tuple[str, ...]
    dataset_version_id: str
    training_run_id: str
    model_version_before: str
    model_version_after: str
    unlearning_method: str
    verification_level: VerificationLevel
    metrics: tuple[MetricEvidence, ...]
    reviewer: str
    review_decision: ReviewDecision
    reviewed_at: datetime
    promoted: bool
    simulated_consent: bool = True

    @property
    def successful(self) -> bool:
        """An operation succeeds only after approval and promotion."""
        return self.review_decision is ReviewDecision.APPROVED and self.promoted

    def to_json(self) -> str:
        payload = asdict(self)
        payload["verification_level"] = self.verification_level.value
        payload["review_decision"] = self.review_decision.value
        payload["reviewed_at"] = self.reviewed_at.isoformat()
        payload["successful"] = self.successful
        return json.dumps(payload, sort_keys=True, indent=2)

    def to_markdown(self) -> str:
        metric_lines = []
        for metric in self.metrics:
            value = "not measured" if metric.value is None else str(metric.value)
            unit = f" {metric.unit}" if metric.unit else ""
            note = f" ({metric.note})" if metric.note else ""
            metric_lines.append(
                f"- {metric.name}: {value}{unit}; n={metric.sample_count}{note}"
            )
        metrics = "\n".join(metric_lines) if metric_lines else "- No metrics recorded"
        artists = ", ".join(self.revoked_artists) or "None"
        return (
            "# Machine Unlearning Evidence Record\n\n"
            f"- Request: {self.request_id}\n"
            f"- Simulated consent: {str(self.simulated_consent).lower()}\n"
            f"- Revoked artists: {artists}\n"
            f"- Dataset version: {self.dataset_version_id}\n"
            f"- Training run: {self.training_run_id}\n"
            f"- Model before: {self.model_version_before}\n"
            f"- Model after: {self.model_version_after}\n"
            f"- Method: {self.unlearning_method}\n"
            f"- Verification level: {self.verification_level.value.upper()}\n"
            f"- Review: {self.review_decision.value} by {self.reviewer} at "
            f"{self.reviewed_at.isoformat()}\n"
            f"- Promoted: {str(self.promoted).lower()}\n"
            f"- Successful: {str(self.successful).lower()}\n\n"
            "## Metrics\n\n"
            f"{metrics}\n"
        )

