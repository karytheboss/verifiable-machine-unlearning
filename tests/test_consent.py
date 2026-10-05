from unittest import TestCase

from verifiable_unlearning.consent.registry import ConsentRegistry
from verifiable_unlearning.domain.enums import ConsentState, RequestKind


class ConsentRegistryTests(TestCase):
    def test_revocation_is_pending_until_finalized(self) -> None:
        registry = ConsentRegistry(("monet",))
        registry.begin(artist_id="monet", kind=RequestKind.REVOKE, request_id="r1")
        self.assertEqual(registry.current("monet").state, ConsentState.REVOCATION_PENDING)
        registry.finalize(artist_id="monet", request_id="r1")
        self.assertEqual(registry.current("monet").state, ConsentState.REVOKED)

    def test_cancelled_regrant_returns_to_revoked(self) -> None:
        registry = ConsentRegistry(("monet",))
        registry.begin(artist_id="monet", kind=RequestKind.REVOKE, request_id="r1")
        registry.finalize(artist_id="monet", request_id="r1")
        registry.begin(artist_id="monet", kind=RequestKind.REGRANT, request_id="r2")
        registry.cancel(artist_id="monet", request_id="r2")
        self.assertEqual(registry.current("monet").state, ConsentState.REVOKED)

