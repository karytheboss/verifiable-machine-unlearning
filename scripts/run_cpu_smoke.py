"""Run the entire governance workflow with CPU-only deterministic stubs."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from verifiable_unlearning.audit.chain import AuditChain, verify_chain
from verifiable_unlearning.domain.enums import RequestKind, ReviewDecision
from verifiable_unlearning.domain.versioning import VersionKey
from verifiable_unlearning.evaluation.stub import StubEvaluator
from verifiable_unlearning.unlearning.stub import StubUnlearningStrategy
from verifiable_unlearning.unlearning.modular import CreatorAdapter, ModularVersion, dataset_without_artists, derive_dataset_revision, verify_revocation
from verifiable_unlearning.workflow.state_machine import RemovalWorkflow


def run_smoke_workflow() -> dict[str, object]:
    """Exercise revoke, edit, verify, review, promote, audit and re-grant."""
    audit = AuditChain()
    unlearner = StubUnlearningStrategy()
    evaluator = StubEvaluator()

    revoke = RemovalWorkflow(
        request_id="request-revoke-monet",
        kind=RequestKind.REVOKE,
        target_artists=("claude-monet",),
        before_revoked=(),
    )
    audit.append(
        event_type="request.submitted",
        entity_type="request",
        entity_id=revoke.request_id,
        actor="cpu-smoke",
        payload={"kind": revoke.kind.value, "simulated": True},
    )
    revoke.validate()
    revoke.record_impact_analysis()
    revoke.start_unlearning()

    revoke_key = VersionKey.create(
        original_model_id="model-original",
        revoked_artists=revoke.desired_revoked,
        method="uce-stub",
        method_config_hash="config-v1",
    )
    revoke_delta = unlearner.apply(revoke_key)
    revoke.register_candidate()
    verification = evaluator.evaluate(has_reference=True)
    revoke.complete_verification(verification.level)
    revoke.review(ReviewDecision.APPROVED)
    revoke.promote()
    audit.append(
        event_type="model.promoted",
        entity_type="model_version",
        entity_id=revoke_delta.delta_sha256,
        actor="human-reviewer",
        payload={
            "verification_level": verification.level.value,
            "stub": verification.is_stub,
            "revoked_artists": list(revoke.desired_revoked),
        },
    )

    regrant = RemovalWorkflow(
        request_id="request-regrant-monet",
        kind=RequestKind.REGRANT,
        target_artists=("claude-monet",),
        before_revoked=revoke.desired_revoked,
    )
    regrant.validate()
    regrant.record_impact_analysis()
    regrant.start_unlearning()
    original_key = VersionKey.create(
        original_model_id="model-original",
        revoked_artists=regrant.desired_revoked,
        method="original",
        method_config_hash="config-v1",
    )
    original_result = unlearner.apply(original_key)
    regrant.register_candidate()
    regrant_verification = evaluator.evaluate(has_reference=True)
    regrant.complete_verification(regrant_verification.level)
    regrant.review(ReviewDecision.APPROVED)
    regrant.promote()
    audit.append(
        event_type="model.promoted",
        entity_type="model_version",
        entity_id=original_result.delta_sha256,
        actor="human-reviewer",
        payload={"revoked_artists": list(regrant.desired_revoked), "stub": True},
    )

    return {
        "revoke": {
            "status": revoke.status.value,
            "desired_revoked": list(revoke.desired_revoked),
            "delta": asdict(revoke_delta),
        },
        "regrant": {
            "status": regrant.status.value,
            "desired_revoked": list(regrant.desired_revoked),
        },
        "audit_events": len(audit.records),
        "audit_valid": verify_chain(audit.records),
        "stub_evidence": True,
        "modular": run_modular_smoke(),
    }


def run_modular_smoke() -> dict[str, object]:
    """Exercise logical tombstoning, dataset exclusion, review and escrow restore."""
    catalog = {
        "claude-monet": CreatorAdapter("claude-monet", "zst03", "a" * 64, "train-monet"),
        "salvador-dali": CreatorAdapter("salvador-dali", "zst04", "b" * 64, "train-dali"),
    }
    artworks = {"monet-train": "claude-monet", "dali-train": "salvador-dali"}
    _, old_dataset = dataset_without_artists(artworks, [])
    revision = derive_dataset_revision(previous_number=1, previous_hash=old_dataset,
                                       artwork_artist=artworks, revoked_artists=["claude-monet"])
    retained, new_dataset = revision.kept_artworks, revision.manifest_hash
    original = ModularVersion.create(base_model_id="sd15", dataset_version_hash=old_dataset,
                                     granted_artists=catalog, catalog=catalog)
    candidate = ModularVersion.create(base_model_id="sd15", dataset_version_hash=new_dataset,
                                      granted_artists=["salvador-dali"], catalog=catalog)
    checks = verify_revocation(original, candidate, "claude-monet", catalog)
    if not all(checks.values()) or retained != ("dali-train",):
        raise AssertionError("Modular exactness checks failed")
    # The governance gate is still explicit even when structural checks pass.
    workflow = RemovalWorkflow(request_id="modular-revoke", kind=RequestKind.REVOKE,
                               target_artists=("claude-monet",), before_revoked=())
    workflow.validate(); workflow.record_impact_analysis(); workflow.start_unlearning()
    workflow.register_candidate(); workflow.complete_verification(StubEvaluator().evaluate(has_reference=True).level)
    workflow.review(ReviewDecision.APPROVED); workflow.promote()
    modular_audit = AuditChain()
    modular_audit.append(event_type="adapter.tombstoned", entity_type="adapter",
                         entity_id="claude-monet", actor="cpu-smoke",
                         payload={"sha256": catalog["claude-monet"].sha256,
                                  "removed_from_active_set": True, "escrow_retained": True})
    modular_audit.append(event_type="dataset.derived", entity_type="dataset_version",
                         entity_id=new_dataset, actor="cpu-smoke",
                         payload={"parent": old_dataset, "version_number": revision.number})
    modular_audit.append(event_type="model.promoted", entity_type="model_version",
                         entity_id=candidate.version_hash, actor="human-reviewer",
                         payload={"structural_checks": checks, "simulated": True})
    restored = ModularVersion.create(base_model_id="sd15", dataset_version_hash=old_dataset,
                                     granted_artists=catalog, catalog=catalog)
    return {"structural_checks": checks, "reviewed_status": workflow.status.value,
            "revoked_adapter_tombstoned": "claude-monet" not in candidate.granted_artists,
            "regrant_restored_original_identity": restored.version_hash == original.version_hash,
            "dataset_revision_number": revision.number,
            "audit_valid": verify_chain(modular_audit.records),
            "simulated": True}


def main() -> None:
    print(json.dumps(run_smoke_workflow(), indent=2, default=str))


if __name__ == "__main__":
    main()

