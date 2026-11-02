"""Exercise real durable workflow; inference is deliberately not run on CPU."""
import tempfile
from pathlib import Path

import pytest

from verifiable_unlearning.runtime import RuntimeStore


@pytest.fixture
def store():
    with tempfile.TemporaryDirectory() as directory:
        instance = RuntimeStore(Path(directory) / "runtime.db", {"monet": "Monet", "dali": "Dali"})
        yield instance
        instance.engine.dispose()


def candidate(store, revoke=True):
    request = store.submit("monet", revoke, "creator", "simulated permission change")
    store.candidate(request, {"revoked": ["monet"] if revoke else [], "delta_sha256": "a"*64, "adapter_sha256": "b"*64})
    row = store.snapshot()["requests"][-1]
    dimensions = ["target_removal", "retention", "content", "quality", "residual_information"]
    report = {"candidate_id": row["candidate"], "delta_sha256": "a"*64, "level": "PARTIAL", "metrics": {key: {"test_fixture_score": 0.5} for key in dimensions}, "sample_counts": dict.fromkeys(dimensions, 2), "flags": dict.fromkeys(dimensions, True)}
    return request, report


def test_revoke_review_regrant_persists_and_audits(store):
    store.bind_original("b"*64, "c"*64)
    request, report = candidate(store)
    assert store.snapshot()["active"] == "original"
    store.attach_evaluation(request, report)
    store.review(request, True, "reviewer", "test evidence only")
    assert store.snapshot()["versions"][store.snapshot()["active"]]["revoked"] == ["monet"]
    request, report = candidate(store, False)
    store.attach_evaluation(request, report)
    store.review(request, True, "reviewer", "restore permissions")
    state = store.snapshot()
    assert state["versions"][state["active"]]["revoked"] == []
    assert store.audit_valid(state)
    state["events"][0]["actor"] = "tampered"
    assert not store.audit_valid(state)


def test_failure_and_missing_evidence_cannot_promote(store):
    request, report = candidate(store)
    with pytest.raises(ValueError):
        store.review(request, True, "reviewer", "approve")
    report["flags"]["retention"] = False
    store.attach_evaluation(request, report)
    with pytest.raises(ValueError):
        store.review(request, True, "reviewer", "approve")
    assert store.snapshot()["active"] == "original"
    store.review(request, False, "reviewer", "retention failure")
    assert store.snapshot()["requests"][0]["status"] == "rejected"


def test_wrong_artifact_or_second_pending_request_rejected(store):
    request, report = candidate(store)
    report["delta_sha256"] = "c"*64
    with pytest.raises(ValueError):
        store.attach_evaluation(request, report)
    with pytest.raises(ValueError):
        store.submit("dali", True, "creator", "second request")
    with pytest.raises(ValueError):
        store.candidate(request, {"revoked": [], "delta_sha256": "a"*64})


def test_database_survives_new_store_instance(tmp_path):
    first = RuntimeStore(tmp_path / "state.db", {"monet": "Monet"})
    first.submit("monet", True, "creator", "reason")
    second = RuntimeStore(tmp_path / "state.db", {"monet": "Monet"})
    assert len(second.snapshot()["requests"]) == 1
    second.bind_original("a"*64, "b"*64)
    with pytest.raises(ValueError):
        second.bind_original("c"*64, "b"*64)
    first.engine.dispose()
    second.engine.dispose()


def test_demo_activation_requires_acknowledgement_and_never_verifies(store):
    request, report = candidate(store)
    report["flags"]["retention"] = False
    store.attach_evaluation(request, report)
    for reviewer, notes, ack in [("Karan", "demo", False), ("", "demo", True), ("Karan", "", True)]:
        with pytest.raises(ValueError):
            store.activate_demo(request, reviewer, notes, acknowledged=ack)
    assert store.snapshot()["active"] == "original"
    store.activate_demo(request, "Karan", "Reviewed for course demonstration", acknowledged=True)
    state = store.snapshot()
    assert state["versions"][state["active"]]["revoked"] == ["monet"]
    assert state["versions"][state["active"]]["verification"] == "UNVERIFIED"
    assert state["requests"][-1]["status"] == "demo_activated"
    assert state["requests"][-1]["successful_unlearning"] is False
    assert state["requests"][-1]["evaluation"]["flags"] == report["flags"]
    assert state["events"][-1]["kind"] == "review.demo_activated"
    assert store.audit_valid(state)
    with pytest.raises(ValueError):
        store.activate_demo(request, "Karan", "repeat", acknowledged=True)
    regrant, _ = candidate(store, False)
    store.activate_demo(regrant, "Karan", "Restore for demo", acknowledged=True)
    state = store.snapshot()
    assert state["versions"][state["active"]]["revoked"] == []


def test_demo_activation_cannot_skip_candidate_build(store):
    request = store.submit("monet", True, "Karan", "demo")
    with pytest.raises(ValueError):
        store.activate_demo(request, "Karan", "demo", acknowledged=True)
    assert store.snapshot()["active"] == "original"
