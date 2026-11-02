"""Functional research deployment UI backed by durable state and live inference."""
import hmac
import io
import json
import os
from pathlib import Path

import streamlit as st
import yaml
from PIL import Image
from sqlalchemy.exc import SQLAlchemyError

from verifiable_unlearning.runtime import RuntimeStore

ROOT = Path(__file__).resolve().parents[1]
ARTISTS = {a["id"]: a["canonical_name"] for a in yaml.safe_load((ROOT / "configs/artists.final.yaml").read_text())["artists"]}


@st.cache_resource
def store():
    return RuntimeStore(Path(os.environ.get("UNLEARNING_STATE", str(ROOT / "data/runtime.db"))), ARTISTS)


@st.cache_resource
def inference():
    from verifiable_unlearning.live_inference import LiveInference
    original = os.environ.get("UNLEARNING_ORIGINAL_DIR")
    if not original:
        raise RuntimeError("Start the live Colab notebook to connect your ORIGINAL adapter and T4.")
    engine = LiveInference(Path(original), Path(os.environ.get("UNLEARNING_DELTAS", str(ROOT / "data/runtime_deltas"))), ARTISTS,
                           base_revision=os.environ.get("UNLEARNING_BASE_REVISION"))
    store().bind_original(engine.adapter_hash, engine.recipe_hash, engine.base_revision)
    return engine


def attempt(fn):
    try:
        fn()
        st.rerun()
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, StopIteration, SQLAlchemyError) as exc:
        st.error(str(exc))


def generate():
    st.title("Generate")
    s = store().snapshot()
    if st.session_state.get("last_active_version") != s["active"]:
        st.session_state.selected_model = s["active"]
        st.session_state.last_active_version = s["active"]
    selected = st.selectbox("Model version", list(s["versions"]), key="selected_model", format_func=lambda k: f"{k[:12]} · {s['versions'][k]['status']}")
    version = s["versions"][selected]
    st.caption(f"Revoked artists: {', '.join(ARTISTS[a] for a in version['revoked']) or 'none'} · Verification: {version['verification']}")
    if version.get("activation_mode") == "demo_unverified":
        st.warning("Active for demonstration only — unverified. This model may still retain the target style or damage other styles.")
    if selected != s["active"]:
        st.warning("Candidate preview only. This version is not serving as ACTIVE.")
    artist = st.selectbox("Artist", list(ARTISTS), format_func=ARTISTS.get)
    prompt = st.text_input("Content prompt", "a small house beside a river")
    upload = st.file_uploader("Optional content image", type=["png", "jpg", "jpeg", "webp"])
    strength = st.slider("Image transformation strength", .1, .85, .55, .05)
    seed = st.number_input("Seed", 0, 2147483647, 42)
    maximum = max(4, min(30, int(os.environ.get("UNLEARNING_MAX_STEPS", "22"))))
    steps = st.slider("Diffusion steps", 4, maximum, min(22, maximum)) if maximum > 4 else 4
    if maximum == 4:
        st.caption("Benchmark limited this runtime to 4 diffusion steps.")
    if not os.environ.get("UNLEARNING_ORIGINAL_DIR"):
        st.info("The persistent request and evidence tools work locally. Image generation connects when this app runs on your Colab T4 using notebook 26.")
    if st.button("Generate image", type="primary"):
        try:
            image = None
            if upload:
                if upload.size > 10*1024*1024:
                    raise ValueError("Upload must be under 10 MB")
                image = Image.open(io.BytesIO(upload.getvalue()))
                if image.width*image.height > 20_000_000:
                    raise ValueError("Upload must be under 20 megapixels")
                image.load()
            with st.spinner("Generating with the selected model weights…"):
                result, metadata = inference().generate(version, artist, prompt, int(seed), steps, strength, image)
                metadata.update(verification=version["verification"], activation_mode=version.get("activation_mode", "initial"))
                store().generation(metadata)
            buffer = io.BytesIO()
            result.save(buffer, format="PNG")
            st.session_state.generated = (buffer.getvalue(), metadata)
        except Exception as exc:
            st.error(f"Generation did not complete: {exc}")
    if "generated" in st.session_state:
        data, metadata = st.session_state.generated
        if metadata["version"] != selected:
            st.info("This is your previous result, served by a different version. Generate again to use the selected model.")
        st.image(data, caption=f"Served by {metadata['version'][:12]} · {metadata['seconds']:.1f}s")
        st.download_button("Download image", data, "generated.png", "image/png")
        st.json(metadata, expanded=False)


def permissions():
    st.title("Creator Permissions")
    s = store().snapshot()
    revoked = s["versions"][s["active"]]["revoked"]
    st.dataframe([{"Artist": name, "Effective permission": "revoked" if key in revoked else "granted"} for key, name in ARTISTS.items()], hide_index=True)
    with st.form("request"):
        artist = st.selectbox("Creator", list(ARTISTS), format_func=ARTISTS.get)
        action = st.radio("Requested change", ["Revoke", "Re-grant"], horizontal=True)
        actor = st.text_input("Your name")
        reason = st.text_area("Reason")
        if st.form_submit_button("Submit removal / re-grant request"):
            attempt(lambda: store().submit(artist, action == "Revoke", actor, reason))
    st.caption("Permission changes become effective after human-reviewed activation. Demo activation is labelled UNVERIFIED and does not establish successful forgetting. Consent is simulated.")


def review():
    st.title("Processing and Review")
    st.caption("Review screen v2 · Demo activation does not require a JSON upload.")
    requests = list(reversed(store().snapshot()["requests"]))
    if not requests:
        st.info("Submit a creator permission request to begin.")
    for r in requests:
        with st.expander(f"{ARTISTS[r['artist']]} · {r['action']} · {r['status']}", expanded=r["status"] in ("submitted", "candidate")):
            st.json(r, expanded=False)
            if r["status"] == "submitted":
                st.write("Impact: the serving model changes; ORIGINAL remains the immutable parent. The candidate covers the entire requested revoked set.")
                if st.button("Build UCE candidate", key="build"+r["id"]):
                    def build():
                        with st.spinner("Building or reusing the cached delta…"):
                            artifact = inference().build(r["revoked"])
                            store().candidate(r["id"], artifact)
                    attempt(build)
            if r["status"] in ("submitted", "candidate"):
                reviewer = st.text_input("Reviewer name", key="reviewer"+r["id"])
                notes = st.text_area("Review notes", key="notes"+r["id"])
                if r["status"] == "candidate":
                    demo, verified = st.tabs(["Activate for course demo", "Verified promotion"])
                    with demo:
                        st.info("No JSON needed here. Preview the candidate on Generate, then acknowledge demo use below.")
                        acknowledged = st.checkbox(
                            "I reviewed the candidate and accept using it for demonstration with missing or failed evaluation. This does not verify forgetting.",
                            key="demo_ack"+r["id"],
                        )
                        if st.button("Activate for demo — unverified", type="primary", disabled=not acknowledged or not reviewer.strip() or not notes.strip(), key="demo"+r["id"]):
                            attempt(lambda: store().activate_demo(r["id"], reviewer, notes, acknowledged=acknowledged))
                        if not reviewer.strip() or not notes.strip():
                            st.caption("Enter reviewer name and notes above, then tick the acknowledgement.")
                    with verified:
                        st.caption("This separate route requires a passing, measured evaluation tied to this candidate. Existing failed reports cannot enable verified promotion.")
                        evidence = st.file_uploader("Evaluation JSON", type=["json"], key="eval"+r["id"])
                        if evidence and st.button("Attach evaluation", key="attach"+r["id"]):
                            attempt(lambda: store().attach_evaluation(r["id"], json.loads(evidence.getvalue())))
                        st.caption("Required: candidate_id, delta_sha256, level, metrics, sample_counts and flags for target_removal, retention, content, quality, residual_information. Each dimension needs named finite numeric measurements and at least two samples. FULL also requires reference_sha256. Reports are reviewer-supplied; the app does not independently recompute them.")
                        candidate = store().snapshot()["versions"][r["candidate"]]
                        dimensions = ["target_removal", "retention", "content", "quality", "residual_information"]
                        template = {"candidate_id": candidate["id"], "delta_sha256": candidate["delta_sha256"], "level": "PARTIAL", "metrics": {key: {} for key in dimensions}, "sample_counts": dict.fromkeys(dimensions, 0), "flags": dict.fromkeys(dimensions, False), "note": "INCOMPLETE TEMPLATE: populate only from measured evaluation; not eligible for promotion."}
                        st.download_button("Download this candidate's blank evidence template", json.dumps(template, indent=2), "evaluation-template.json", "application/json", key="template"+r["id"])
                        approved = r.get("evaluation", {}).get("flags", {})
                        if not approved:
                            st.caption("Verified promotion is disabled: no evaluation is attached.")
                        elif not all(approved.values()):
                            st.warning("Failed checks: " + ", ".join(k for k, v in approved.items() if not v))
                        if st.button("Approve and promote", disabled=not approved or not all(approved.values()), key="approve"+r["id"]):
                            attempt(lambda: store().review(r["id"], True, reviewer, notes))
                if st.button("Reject request", key="reject"+r["id"]):
                    attempt(lambda: store().review(r["id"], False, reviewer, notes))
            elif r["status"] == "demo_activated":
                st.success("Request accepted for demonstration. Its model version was activated; forgetting remains UNVERIFIED.")


def results():
    st.title("Verification Results")
    st.warning("Prior UCE experiments failed retention. No successful forgetting result is inferred from a changed image.")
    for path in sorted((ROOT / "results/figures").glob("*.png")):
        st.image(str(path))
    for r in store().snapshot()["requests"]:
        if "evaluation" in r:
            with st.expander(r["id"]):
                st.json(r["evaluation"])
    for path in sorted((ROOT / "results").glob("*.json")):
        with st.expander(path.stem):
            try:
                st.json(json.loads(path.read_text(encoding="utf-8-sig")))
            except (ValueError, OSError) as exc:
                st.error(f"Cannot read {path.name}: {exc}")


def lineage():
    st.title("Model and request lineage")
    s = store().snapshot()
    st.write("Active version:", s["active"])
    st.json(s["versions"])
    st.json(s["requests"])
    st.caption("Candidate records include ORIGINAL adapter and training recipe hashes. Data was curated from huggan/wikiart; training images remain on Drive.")
    st.json(json.loads((ROOT / "results/wikiart_subset_build.json").read_text()))


def audit():
    st.title("Audit and Export")
    s = store().snapshot()
    st.metric("Audit chain", "VALID" if store().audit_valid(s) else "INVALID")
    st.dataframe([{**event, "payload": json.dumps(event["payload"], sort_keys=True)} for event in s["events"]], use_container_width=True)
    st.download_button("Export complete evidence JSON", json.dumps(s, indent=2), "deployment-evidence.json", "application/json")
    active = s["versions"][s["active"]]
    report = "# Deployment evidence\n\nActive version: " + s["active"] + "\n\nVerification: " + active["verification"] + "\n\nActivation: " + active.get("activation_mode", "initial") + "\n\nSimulated creator consent. Demo activation does not establish successful unlearning.\n\n" + "\n".join(f"- {r['id']}: {r['action']} {r['artist']}, {r['status']}" for r in s["requests"])
    st.download_button("Export readable report", report, "deployment-report.md", "text/markdown")


def main():
    st.set_page_config(page_title="Verifiable Unlearning", layout="wide")
    password = os.environ.get("UNLEARNING_PASSWORD")
    if password and not st.session_state.get("authenticated"):
        supplied = st.text_input("Demo access password", type="password")
        if st.button("Sign in"):
            if hmac.compare_digest(supplied.encode("utf-8"), password.encode("utf-8")):
                st.session_state.authenticated = True
                st.rerun()
            st.error("Incorrect password")
        st.stop()
    st.sidebar.title("Verifiable Unlearning")
    st.sidebar.caption("LIVE T4" if os.environ.get("UNLEARNING_ORIGINAL_DIR") else "LOCAL · persistent governance")
    st.sidebar.caption("Simulated consent · research prototype")
    try:
        current = store().snapshot()
    except (ValueError, OSError, SQLAlchemyError) as exc:
        st.error(f"Deployment state needs attention: {exc}")
        st.stop()
    active = current["versions"][current["active"]]
    if active.get("activation_mode") == "demo_unverified":
        st.sidebar.warning("Active demo model · UNVERIFIED")
    st.navigation([st.Page(generate, title="Generate", default=True), st.Page(permissions, title="Creator Permissions"), st.Page(review, title="Processing and Review"), st.Page(results, title="Verification Results"), st.Page(lineage, title="Lineage"), st.Page(audit, title="Audit Report")]).run()
