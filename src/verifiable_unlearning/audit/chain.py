"""Hash-chained audit events for tamper-evident evidence exports."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Any, Iterable


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class AuditRecord:
    sequence: int
    event_type: str
    entity_type: str
    entity_id: str
    actor: str
    occurred_at: str
    payload: dict[str, Any]
    previous_hash: str
    event_hash: str


def calculate_event_hash(record: AuditRecord) -> str:
    """Calculate the event hash without trusting the stored event_hash value."""
    material = {
        "sequence": record.sequence,
        "event_type": record.event_type,
        "entity_type": record.entity_type,
        "entity_id": record.entity_id,
        "actor": record.actor,
        "occurred_at": record.occurred_at,
        "payload": record.payload,
        "previous_hash": record.previous_hash,
    }
    return sha256(_canonical_json(material).encode("utf-8")).hexdigest()


class AuditChain:
    """In-memory chain used by services and CPU tests before persistence."""

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        return tuple(self._records)

    def append(
        self,
        *,
        event_type: str,
        entity_type: str,
        entity_id: str,
        actor: str,
        payload: dict[str, Any],
        occurred_at: datetime | None = None,
    ) -> AuditRecord:
        timestamp = (occurred_at or datetime.now(timezone.utc)).isoformat()
        previous_hash = self._records[-1].event_hash if self._records else "0" * 64
        pending = AuditRecord(
            sequence=len(self._records) + 1,
            event_type=event_type,
            entity_type=entity_type,
            entity_id=entity_id,
            actor=actor,
            occurred_at=timestamp,
            payload=payload,
            previous_hash=previous_hash,
            event_hash="",
        )
        record = AuditRecord(
            sequence=pending.sequence,
            event_type=pending.event_type,
            entity_type=pending.entity_type,
            entity_id=pending.entity_id,
            actor=pending.actor,
            occurred_at=pending.occurred_at,
            payload=pending.payload,
            previous_hash=pending.previous_hash,
            event_hash=calculate_event_hash(pending),
        )
        self._records.append(record)
        return record


def verify_chain(records: Iterable[AuditRecord]) -> bool:
    """Return True only when links, sequence numbers and hashes all verify."""
    previous_hash = "0" * 64
    for expected_sequence, record in enumerate(records, start=1):
        if record.sequence != expected_sequence or record.previous_hash != previous_hash:
            return False
        if record.event_hash != calculate_event_hash(record):
            return False
        previous_hash = record.event_hash
    return True

