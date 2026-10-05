"""Append-only audit evidence helpers."""

from .repository import append_audit_event, verify_persisted_chain

__all__ = ["append_audit_event", "verify_persisted_chain"]
