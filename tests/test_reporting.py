from datetime import datetime, timezone
import json
from unittest import TestCase

from verifiable_unlearning.domain.enums import ReviewDecision, VerificationLevel
from verifiable_unlearning.reporting.evidence import EvidenceRecord, MetricEvidence


class EvidenceRecordTests(TestCase):
    def make_record(self, *, promoted: bool) -> EvidenceRecord:
        return EvidenceRecord(
            request_id="r1",
            revoked_artists=("monet",),
            targeted_artwork_ids=("a1",),
            dataset_version_id="d1",
            training_run_id="t1",
            model_version_before="original",
            model_version_after="candidate",
            unlearning_method="uce",
            verification_level=VerificationLevel.FULL,
            metrics=(
                MetricEvidence(
                    name="membership_auc",
                    value=None,
                    sample_count=0,
                    note="not collected; no fabricated value",
                ),
            ),
            reviewer="reviewer",
            review_decision=ReviewDecision.APPROVED,
            reviewed_at=datetime(2026, 10, 5, tzinfo=timezone.utc),
            promoted=promoted,
        )

    def test_success_requires_promotion(self) -> None:
        self.assertFalse(self.make_record(promoted=False).successful)
        self.assertTrue(self.make_record(promoted=True).successful)

    def test_json_marks_missing_metric_as_null(self) -> None:
        payload = json.loads(self.make_record(promoted=True).to_json())
        self.assertIsNone(payload["metrics"][0]["value"])
        self.assertEqual(payload["metrics"][0]["sample_count"], 0)
        self.assertTrue(payload["successful"])

