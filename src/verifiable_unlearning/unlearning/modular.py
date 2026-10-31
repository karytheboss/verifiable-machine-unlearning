"""CPU-only identities and exactness checks for isolated creator adapters.

Exactness here means removal of this project's isolated adapter contribution.
It makes no claim about artist knowledge already present in the frozen base.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Iterable, Mapping

from verifiable_unlearning.domain.versioning import canonical_artist_set


def _hash(payload: object) -> str:
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class CreatorAdapter:
    artist_id: str
    token: str
    sha256: str
    training_run_id: str

    def __post_init__(self) -> None:
        if not self.artist_id or not self.token or not self.training_run_id:
            raise ValueError("Adapter artist, token and training run are required")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("Adapter SHA-256 must be lowercase hexadecimal")


@dataclass(frozen=True, slots=True)
class ModularVersion:
    """Logical active store; escrow artifacts are outside this version."""

    base_model_id: str
    dataset_version_hash: str
    granted_artists: tuple[str, ...]
    adapter_hashes: tuple[tuple[str, str], ...]
    version_hash: str

    @classmethod
    def create(
        cls, *, base_model_id: str, dataset_version_hash: str,
        granted_artists: Iterable[str], catalog: Mapping[str, CreatorAdapter],
    ) -> "ModularVersion":
        granted = canonical_artist_set(granted_artists)
        if not base_model_id or not dataset_version_hash:
            raise ValueError("Base and dataset version are required")
        if set(granted) - set(catalog):
            raise ValueError("Every granted artist needs a registered adapter")
        hashes = tuple((artist, catalog[artist].sha256) for artist in granted)
        identity = _hash({"method": "modular", "base": base_model_id,
                          "dataset": dataset_version_hash, "adapters": hashes})
        return cls(base_model_id, dataset_version_hash, granted, hashes, identity)


@dataclass(frozen=True, slots=True)
class DatasetRevision:
    number: int
    parent_hash: str
    manifest_hash: str
    kept_artworks: tuple[str, ...]


def derive_dataset_revision(
    *, previous_number: int, previous_hash: str,
    artwork_artist: Mapping[str, str], revoked_artists: Iterable[str],
) -> DatasetRevision:
    """Create an immutable n+1 lineage record from the training manifest."""
    if previous_number < 1 or not previous_hash:
        raise ValueError("A valid parent dataset version is required")
    kept, digest = dataset_without_artists(artwork_artist, revoked_artists)
    return DatasetRevision(previous_number + 1, previous_hash, digest, kept)


def dataset_without_artists(
    artwork_artist: Mapping[str, str], revoked_artists: Iterable[str]
) -> tuple[tuple[str, ...], str]:
    """Derive a new manifest identity without revoked artists' artworks."""
    revoked = set(canonical_artist_set(revoked_artists))
    kept = tuple(sorted(artwork for artwork, artist in artwork_artist.items() if artist not in revoked))
    return kept, _hash({"artworks": kept, "revoked": sorted(revoked)})


def verify_revocation(
    before: ModularVersion, after: ModularVersion, revoked_artist: str,
    catalog: Mapping[str, CreatorAdapter],
) -> dict[str, bool]:
    """Check structural removal; output quality needs separate experiments."""
    before_hashes = dict(before.adapter_hashes)
    after_hashes = dict(after.adapter_hashes)
    retained = set(before_hashes) - {revoked_artist}
    return {
        "revoked_was_active": revoked_artist in before_hashes,
        "revoked_absent_from_active_store": revoked_artist not in after_hashes,
        "retained_adapter_hashes_unchanged": all(
            after_hashes.get(artist) == before_hashes[artist] == catalog[artist].sha256
            for artist in retained
        ),
        "base_unchanged": before.base_model_id == after.base_model_id,
        "dataset_version_changed": before.dataset_version_hash != after.dataset_version_hash,
    }
