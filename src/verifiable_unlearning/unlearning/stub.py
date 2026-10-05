"""Deterministic CPU stub for workflow tests and REPLAY development."""

from hashlib import sha256

from .base import UnlearningResult
from verifiable_unlearning.domain.versioning import VersionKey


class StubUnlearningStrategy:
    """Produce deterministic fake delta identities without invoking an ML model."""

    def __init__(self) -> None:
        self._cache: dict[VersionKey, UnlearningResult] = {}

    def apply(self, version_key: VersionKey) -> UnlearningResult:
        cached = self._cache.get(version_key)
        if cached is not None:
            return UnlearningResult(
                version_key=cached.version_key,
                delta_sha256=cached.delta_sha256,
                artifact_uri=cached.artifact_uri,
                cache_hit=True,
            )
        material = (
            f"{version_key.original_model_id}|{version_key.revoked_set_hash}|"
            f"{version_key.method}|{version_key.method_config_hash}"
        )
        digest = sha256(material.encode("utf-8")).hexdigest()
        result = UnlearningResult(
            version_key=version_key,
            delta_sha256=digest,
            artifact_uri=f"stub://deltas/{digest}.json",
            cache_hit=False,
        )
        self._cache[version_key] = result
        return result

