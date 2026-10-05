"""CPU-testable consent registry with pending and effective states."""

from dataclasses import dataclass
from datetime import datetime, timezone

from verifiable_unlearning.domain.enums import ConsentState, RequestKind


@dataclass(frozen=True, slots=True)
class ConsentRecord:
    artist_id: str
    state: ConsentState
    request_id: str | None
    recorded_at: datetime


class ConsentRegistry:
    """Track simulated permissions without making pending requests effective."""

    def __init__(self, artist_ids: tuple[str, ...]) -> None:
        now = datetime.now(timezone.utc)
        self._history: dict[str, list[ConsentRecord]] = {
            artist_id: [ConsentRecord(artist_id, ConsentState.GRANTED, None, now)]
            for artist_id in artist_ids
        }

    def current(self, artist_id: str) -> ConsentRecord:
        try:
            return self._history[artist_id][-1]
        except KeyError as error:
            raise KeyError(f"Unknown artist: {artist_id}") from error

    def history(self, artist_id: str) -> tuple[ConsentRecord, ...]:
        self.current(artist_id)
        return tuple(self._history[artist_id])

    def begin(self, *, artist_id: str, kind: RequestKind, request_id: str) -> ConsentRecord:
        current = self.current(artist_id).state
        if kind is RequestKind.REVOKE:
            if current is not ConsentState.GRANTED:
                raise ValueError(f"Cannot revoke artist in state {current.value}")
            state = ConsentState.REVOCATION_PENDING
        else:
            if current is not ConsentState.REVOKED:
                raise ValueError(f"Cannot re-grant artist in state {current.value}")
            state = ConsentState.REGRANT_PENDING
        return self._append(artist_id, state, request_id)

    def finalize(self, *, artist_id: str, request_id: str) -> ConsentRecord:
        current = self.current(artist_id)
        if current.request_id != request_id:
            raise ValueError("Request does not own the artist's pending state")
        if current.state is ConsentState.REVOCATION_PENDING:
            state = ConsentState.REVOKED
        elif current.state is ConsentState.REGRANT_PENDING:
            state = ConsentState.GRANTED
        else:
            raise ValueError(f"Artist has no pending state: {current.state.value}")
        return self._append(artist_id, state, request_id)

    def cancel(self, *, artist_id: str, request_id: str) -> ConsentRecord:
        current = self.current(artist_id)
        if current.request_id != request_id:
            raise ValueError("Request does not own the artist's pending state")
        if current.state is ConsentState.REVOCATION_PENDING:
            state = ConsentState.GRANTED
        elif current.state is ConsentState.REGRANT_PENDING:
            state = ConsentState.REVOKED
        else:
            raise ValueError(f"Artist has no pending state: {current.state.value}")
        return self._append(artist_id, state, request_id)

    def _append(
        self, artist_id: str, state: ConsentState, request_id: str | None
    ) -> ConsentRecord:
        record = ConsentRecord(
            artist_id=artist_id,
            state=state,
            request_id=request_id,
            recorded_at=datetime.now(timezone.utc),
        )
        self._history[artist_id].append(record)
        return record

