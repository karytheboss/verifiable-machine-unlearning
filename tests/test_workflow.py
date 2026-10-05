from unittest import TestCase

from verifiable_unlearning.domain.enums import (
    ModelStatus,
    RequestKind,
    RequestStatus,
    ReviewDecision,
    VerificationLevel,
)
from verifiable_unlearning.domain.errors import InvalidTransitionError, ReviewRequiredError
from verifiable_unlearning.workflow.state_machine import RemovalWorkflow


class WorkflowTests(TestCase):
    def make_workflow(self) -> RemovalWorkflow:
        return RemovalWorkflow(
            request_id="request-1",
            kind=RequestKind.REVOKE,
            target_artists=("artist-a",),
            before_revoked=(),
        )

    def test_out_of_order_operation_is_rejected(self) -> None:
        workflow = self.make_workflow()
        with self.assertRaises(InvalidTransitionError):
            workflow.start_unlearning()

    def test_promotion_requires_human_approval(self) -> None:
        workflow = self.make_workflow()
        workflow.validate()
        workflow.record_impact_analysis()
        workflow.start_unlearning()
        workflow.register_candidate()
        workflow.complete_verification(VerificationLevel.PARTIAL)
        with self.assertRaises(ReviewRequiredError):
            workflow.promote()

    def test_approved_candidate_can_be_promoted(self) -> None:
        workflow = self.make_workflow()
        workflow.validate()
        workflow.record_impact_analysis()
        workflow.start_unlearning()
        workflow.register_candidate()
        workflow.complete_verification(VerificationLevel.FULL)
        workflow.review(ReviewDecision.APPROVED)
        workflow.promote()
        self.assertEqual(workflow.status, RequestStatus.PROMOTED)
        self.assertEqual(workflow.candidate_status, ModelStatus.ACTIVE)

