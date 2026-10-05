from unittest import TestCase

from sqlalchemy.orm import Session

from verifiable_unlearning.audit.repository import append_audit_event, verify_persisted_chain
from verifiable_unlearning.persistence import create_schema, make_engine


class PersistentAuditTests(TestCase):
    def test_persisted_events_form_a_valid_chain(self) -> None:
        engine = make_engine("sqlite+pysqlite:///:memory:")
        create_schema(engine)
        with Session(engine) as session:
            with session.begin():
                append_audit_event(
                    session,
                    request_id=None,
                    event_type="request.submitted",
                    entity_type="request",
                    entity_id="r1",
                    actor="tester",
                    payload={"simulated": True},
                )
                append_audit_event(
                    session,
                    request_id=None,
                    event_type="request.validated",
                    entity_type="request",
                    entity_id="r1",
                    actor="tester",
                    payload={},
                )
            self.assertTrue(verify_persisted_chain(session))

