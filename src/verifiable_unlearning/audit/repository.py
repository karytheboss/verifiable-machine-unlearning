"""Persistence helpers for append-only audit events."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from verifiable_unlearning.persistence.models import AuditEvent


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _timestamp_text(value: datetime) -> str:
    """Normalize SQLite's naive timestamp round-trip to an explicit UTC string."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def append_audit_event(
    session: Session,
    *,
    request_id: str | None,
    event_type: str,
    entity_type: str,
    entity_id: str,
    actor: str,
    payload: dict[str, Any],
    occurred_at: datetime | None = None,
) -> AuditEvent:
    """Append one event and link it to the last persisted audit-event hash."""
    previous = session.scalar(select(AuditEvent).order_by(AuditEvent.sequence.desc()).limit(1))
    sequence = (previous.sequence if previous else 0) + 1
    previous_hash = previous.event_hash if previous else "0" * 64
    timestamp = occurred_at or datetime.now(timezone.utc)
    material = {
        "sequence": sequence,
        "event_type": event_type,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "actor": actor,
        "occurred_at": _timestamp_text(timestamp),
        "payload": payload,
        "previous_hash": previous_hash,
    }
    event = AuditEvent(
        id=str(uuid4()),
        sequence=sequence,
        request_id=request_id,
        event_type=event_type,
        entity_type=entity_type,
        entity_id=entity_id,
        actor=actor,
        occurred_at=timestamp,
        payload=payload,
        previous_hash=previous_hash,
        event_hash=sha256(_canonical_json(material).encode("utf-8")).hexdigest(),
    )
    session.add(event)
    session.flush()
    return event


def verify_persisted_chain(session: Session) -> bool:
    """Verify persisted order, links and hashes without changing the database."""
    events = session.scalars(select(AuditEvent).order_by(AuditEvent.sequence)).all()
    previous_hash = "0" * 64
    for expected_sequence, event in enumerate(events, start=1):
        if event.sequence != expected_sequence or event.previous_hash != previous_hash:
            return False
        material = {
            "sequence": event.sequence,
            "event_type": event.event_type,
            "entity_type": event.entity_type,
            "entity_id": event.entity_id,
            "actor": event.actor,
            "occurred_at": _timestamp_text(event.occurred_at),
            "payload": event.payload,
            "previous_hash": event.previous_hash,
        }
        expected_hash = sha256(_canonical_json(material).encode("utf-8")).hexdigest()
        if event.event_hash != expected_hash:
            return False
        previous_hash = event.event_hash
    return True
