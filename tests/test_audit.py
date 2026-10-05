from dataclasses import replace
from datetime import datetime, timezone
from unittest import TestCase

from verifiable_unlearning.audit.chain import AuditChain, verify_chain


class AuditChainTests(TestCase):
    def test_valid_chain_verifies(self) -> None:
        chain = AuditChain()
        timestamp = datetime(2026, 10, 5, tzinfo=timezone.utc)
        chain.append(
            event_type="request.submitted",
            entity_type="request",
            entity_id="r1",
            actor="tester",
            payload={"simulated": True},
            occurred_at=timestamp,
        )
        chain.append(
            event_type="request.validated",
            entity_type="request",
            entity_id="r1",
            actor="tester",
            payload={},
            occurred_at=timestamp,
        )
        self.assertTrue(verify_chain(chain.records))

    def test_payload_tampering_is_detected(self) -> None:
        chain = AuditChain()
        record = chain.append(
            event_type="model.promoted",
            entity_type="model",
            entity_id="m1",
            actor="reviewer",
            payload={"approved": True},
        )
        tampered = replace(record, payload={"approved": False})
        self.assertFalse(verify_chain([tampered]))

