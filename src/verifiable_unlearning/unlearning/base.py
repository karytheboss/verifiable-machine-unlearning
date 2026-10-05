"""Pluggable unlearning contract shared by the CPU stub and UCE."""

from dataclasses import dataclass
from typing import Protocol

from verifiable_unlearning.domain.versioning import VersionKey


@dataclass(frozen=True, slots=True)
class UnlearningResult:
    version_key: VersionKey
    delta_sha256: str
    artifact_uri: str
    cache_hit: bool


class UnlearningStrategy(Protocol):
    """Create or retrieve a model delta for one exact revoked set."""

    def apply(self, version_key: VersionKey) -> UnlearningResult:
        """Apply model-level unlearning from ORIGINAL or return a cached delta."""
        ...

