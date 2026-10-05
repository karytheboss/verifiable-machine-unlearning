"""Pure functions for exact revoked-set model versioning."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable

from .enums import RequestKind


def canonical_artist_set(artist_ids: Iterable[str]) -> tuple[str, ...]:
    """Return a deterministic, duplicate-free tuple of non-empty artist IDs."""
    normalized = {artist_id.strip().lower() for artist_id in artist_ids if artist_id.strip()}
    return tuple(sorted(normalized))


def revoked_set_hash(artist_ids: Iterable[str]) -> str:
    """Hash a canonical revoked set; order and duplicate inputs do not matter."""
    payload = "\n".join(canonical_artist_set(artist_ids)).encode("utf-8")
    return sha256(payload).hexdigest()


def derive_revoked_set(
    current_revoked: Iterable[str],
    requested_artists: Iterable[str],
    kind: RequestKind,
) -> tuple[str, ...]:
    """Apply a revoke or re-grant request to the current exact revoked set."""
    current = set(canonical_artist_set(current_revoked))
    requested = set(canonical_artist_set(requested_artists))
    if not requested:
        raise ValueError("A request must target at least one artist")
    if kind is RequestKind.REVOKE:
        return canonical_artist_set(current | requested)
    if kind is RequestKind.REGRANT:
        return canonical_artist_set(current - requested)
    raise ValueError(f"Unsupported request kind: {kind}")


@dataclass(frozen=True, slots=True)
class VersionKey:
    """Cache identity for a model produced from one immutable ORIGINAL."""

    original_model_id: str
    revoked_artists: tuple[str, ...]
    method: str
    method_config_hash: str

    @classmethod
    def create(
        cls,
        *,
        original_model_id: str,
        revoked_artists: Iterable[str],
        method: str,
        method_config_hash: str,
    ) -> "VersionKey":
        if not original_model_id.strip():
            raise ValueError("original_model_id is required")
        return cls(
            original_model_id=original_model_id.strip(),
            revoked_artists=canonical_artist_set(revoked_artists),
            method=method.strip().lower(),
            method_config_hash=method_config_hash.strip().lower(),
        )

    @property
    def revoked_set_hash(self) -> str:
        return revoked_set_hash(self.revoked_artists)

