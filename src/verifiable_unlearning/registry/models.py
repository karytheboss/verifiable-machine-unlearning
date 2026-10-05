"""In-memory model registry used by domain tests and the REPLAY backend."""

from dataclasses import dataclass, replace

from verifiable_unlearning.domain.enums import ModelStatus, VerificationLevel
from verifiable_unlearning.domain.errors import ReviewRequiredError
from verifiable_unlearning.domain.versioning import VersionKey


@dataclass(frozen=True, slots=True)
class ModelRecord:
    id: str
    key: VersionKey
    delta_sha256: str | None
    status: ModelStatus
    verification_level: VerificationLevel | None = None


class ModelRegistry:
    """Enforce one active model and cache every exact revoked set."""

    def __init__(self, original: ModelRecord) -> None:
        if original.key.revoked_artists:
            raise ValueError("ORIGINAL cannot contain revoked artists")
        if original.status is not ModelStatus.ACTIVE:
            raise ValueError("ORIGINAL must start active")
        self._records: dict[str, ModelRecord] = {original.id: original}
        self._cache: dict[VersionKey, str] = {original.key: original.id}
        self._active_id = original.id

    @property
    def active(self) -> ModelRecord:
        return self._records[self._active_id]

    def get(self, model_id: str) -> ModelRecord:
        return self._records[model_id]

    def find_cached(self, key: VersionKey) -> ModelRecord | None:
        model_id = self._cache.get(key)
        return self._records[model_id] if model_id else None

    def register_candidate(
        self,
        *,
        model_id: str,
        key: VersionKey,
        delta_sha256: str | None,
        verification_level: VerificationLevel,
    ) -> tuple[ModelRecord, bool]:
        cached = self.find_cached(key)
        if cached is not None:
            return cached, True
        record = ModelRecord(
            id=model_id,
            key=key,
            delta_sha256=delta_sha256,
            status=ModelStatus.CANDIDATE,
            verification_level=verification_level,
        )
        self._records[model_id] = record
        self._cache[key] = model_id
        return record, False

    def promote(self, model_id: str, *, human_approved: bool) -> ModelRecord:
        if not human_approved:
            raise ReviewRequiredError("Human approval is required before promotion")
        target = self._records[model_id]
        if target.status not in {ModelStatus.CANDIDATE, ModelStatus.SUPERSEDED}:
            if target.status is ModelStatus.ACTIVE:
                return target
            raise ValueError(f"Cannot promote model in status {target.status.value}")
        current = self.active
        self._records[current.id] = replace(current, status=ModelStatus.SUPERSEDED)
        promoted = replace(target, status=ModelStatus.ACTIVE)
        self._records[target.id] = promoted
        self._active_id = target.id
        return promoted

