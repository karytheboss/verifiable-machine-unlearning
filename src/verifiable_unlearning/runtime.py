"""Persistent application workflow. No model libraries are imported on CPU."""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from sqlalchemy import create_engine, text


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class RuntimeStore:
    """SQLite transactional deployment registry, independent of experiment imports."""

    def __init__(self, path: Path, artists: dict[str, str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path.as_posix()}", connect_args={"timeout": 30})
        self.artists = artists
        with self.engine.begin() as conn:
            conn.execute(text("CREATE TABLE IF NOT EXISTS deployment_state (id INTEGER PRIMARY KEY, body TEXT NOT NULL)"))
            initial = {"active": "original", "versions": {"original": {"id": "original", "revoked": [], "status": "active", "verification": "UNVERIFIED"}}, "requests": [], "events": [], "generations": []}
            conn.execute(text("INSERT OR IGNORE INTO deployment_state VALUES (1, :body)"), {"body": json.dumps(initial)})

    def snapshot(self) -> dict:
        with self.engine.connect() as conn:
            return json.loads(conn.execute(text("SELECT body FROM deployment_state WHERE id=1")).scalar_one())

    def bind_original(self, adapter_hash: str, recipe_hash: str):
        def change(s):
            original = s["versions"]["original"]
            identity = {"adapter_sha256": adapter_hash, "recipe_sha256": recipe_hash}
            if "adapter_sha256" in original and any(original[k] != v for k, v in identity.items()):
                raise ValueError("Deployment database is bound to a different ORIGINAL; use a separate database")
            if "adapter_sha256" not in original:
                original.update(identity)
                self.event(s, "original.registered", identity, "deployment")
        self._change(change)

    def _change(self, fn):
        with self.engine.connect() as conn:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
            try:
                state = json.loads(conn.execute(text("SELECT body FROM deployment_state WHERE id=1")).scalar_one())
                result = fn(state)
                conn.execute(text("UPDATE deployment_state SET body=:body WHERE id=1"), {"body": json.dumps(state)})
                conn.commit()
                return result
            except Exception:
                conn.rollback()
                raise

    @staticmethod
    def event(state, kind, payload, actor):
        event = {"sequence": len(state["events"])+1, "time": datetime.now(timezone.utc).isoformat(), "kind": kind, "actor": actor, "payload": payload, "previous": state["events"][-1]["hash"] if state["events"] else "0"*64}
        event["hash"] = digest(event)
        state["events"].append(event)

    def submit(self, artist: str, revoke: bool, actor: str, reason: str) -> str:
        if artist not in self.artists or not actor.strip() or not reason.strip():
            raise ValueError("Choose an artist and enter your name and request reason")
        def change(s):
            if any(r["status"] in ("submitted", "candidate") for r in s["requests"]):
                raise ValueError("Resolve the pending request before submitting another")
            revoked = set(s["versions"][s["active"]]["revoked"])
            if (artist in revoked) == revoke:
                raise ValueError("Permission is already in the requested state")
            revoked.add(artist) if revoke else revoked.remove(artist)
            r = {"id": str(uuid4()), "artist": artist, "action": "revoke" if revoke else "regrant", "before": s["active"], "revoked": sorted(revoked), "status": "submitted", "reason": reason, "submitted_by": actor, "simulated_consent": True}
            s["requests"].append(r)
            self.event(s, "request.submitted", r.copy(), actor)
            return r["id"]
        return self._change(change)

    def candidate(self, request_id: str, artifact: dict):
        def change(s):
            r = next(r for r in s["requests"] if r["id"] == request_id)
            if r["status"] != "submitted" or r["before"] != s["active"]:
                raise ValueError("Request is stale or already processed")
            if artifact["revoked"] != r["revoked"]:
                raise ValueError("Artifact targets differ from the request")
            version = digest(artifact)
            s["versions"].setdefault(version, {**artifact, "id": version, "parent": "original", "status": "candidate", "verification": "UNVERIFIED"})
            r.update(status="candidate", candidate=version)
            self.event(s, "candidate.created", {"request": request_id, "version": version, "artifact": artifact}, "processor")
        self._change(change)

    def attach_evaluation(self, request_id: str, report: dict):
        def change(s):
            r = next(r for r in s["requests"] if r["id"] == request_id)
            if r["status"] != "candidate":
                raise ValueError("No reviewable candidate")
            v = s["versions"][r["candidate"]]
            if report.get("candidate_id") != v["id"] or report.get("delta_sha256") != v["delta_sha256"]:
                raise ValueError("Evaluation must identify this candidate and delta hash")
            required = {"target_removal", "retention", "content", "quality", "residual_information"}
            flags = report.get("flags", {})
            if set(flags) != required or any(type(x) is not bool for x in flags.values()):
                raise ValueError("Evaluation needs boolean target_removal, retention, content, quality, residual_information flags")
            if report.get("level") not in ("FULL", "PARTIAL") or not report.get("metrics"):
                raise ValueError("Evaluation level and measured metrics are required")
            if report["level"] == "FULL" and not report.get("reference_sha256"):
                raise ValueError("FULL evaluation requires a reference artifact hash")
            r["evaluation"] = copy.deepcopy(report)
            self.event(s, "evaluation.attached", {"request": request_id, "report": report}, "reviewer-upload")
        self._change(change)

    def review(self, request_id: str, approve: bool, reviewer: str, notes: str):
        if not reviewer.strip() or not notes.strip():
            raise ValueError("Reviewer name and notes are required")
        def change(s):
            r = next(r for r in s["requests"] if r["id"] == request_id)
            if r["status"] not in ("candidate", "submitted") or r["before"] != s["active"]:
                raise ValueError("Request is stale or closed")
            if approve:
                evidence = r.get("evaluation", {})
                if r["status"] != "candidate" or not evidence.get("flags") or not all(evidence["flags"].values()):
                    raise ValueError("Promotion requires passing, artifact-bound evaluation")
                old = s["versions"][s["active"]]
                old["status"] = "superseded"
                s["active"] = r["candidate"]
                s["versions"][s["active"]].update(status="active", verification=evidence["level"], activation_mode="verified")
            r.update(status="promoted" if approve else "rejected", reviewer=reviewer, review_notes=notes)
            self.event(s, "review."+r["status"], {"request": request_id, "candidate": r.get("candidate"), "notes": notes}, reviewer)
        self._change(change)

    def activate_demo(self, request_id: str, reviewer: str, notes: str, *, acknowledged: bool):
        """Human-authorized serving only; never creates passing verification evidence."""
        if acknowledged is not True or not reviewer.strip() or not notes.strip():
            raise ValueError("Demo activation requires reviewer name, notes and explicit acknowledgement")
        def change(s):
            r = next(r for r in s["requests"] if r["id"] == request_id)
            if r["status"] != "candidate" or r["before"] != s["active"]:
                raise ValueError("Build a current candidate before activating it for the demo")
            version = s["versions"][r["candidate"]]
            s["versions"][s["active"]]["status"] = "superseded"
            s["active"] = r["candidate"]
            version.update(status="active", verification="UNVERIFIED", activation_mode="demo_unverified")
            r.update(status="demo_activated", reviewer=reviewer, review_notes=notes,
                     verification="UNVERIFIED", successful_unlearning=False)
            self.event(s, "review.demo_activated", {
                "request": request_id, "candidate": r["candidate"], "notes": notes,
                "acknowledged_unverified": True, "successful_unlearning": False,
                "evaluation": copy.deepcopy(r.get("evaluation")),
            }, reviewer)
        self._change(change)

    def generation(self, metadata: dict):
        def change(s):
            s["generations"].append(metadata)
            self.event(s, "generation.completed", metadata, "generator")
        self._change(change)

    @staticmethod
    def audit_valid(state: dict) -> bool:
        previous = "0"*64
        for i, original in enumerate(state["events"], 1):
            event = dict(original)
            checksum = event.pop("hash")
            if event["previous"] != previous or event["sequence"] != i or digest(event) != checksum:
                return False
            previous = checksum
        return True
