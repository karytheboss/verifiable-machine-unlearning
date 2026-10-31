"""Verification dashboard without fabricated measurements."""

import json
from pathlib import Path

import streamlit as st

from app.replay_data import ARTISTS, EVALUATION_DIMENSIONS, verification_level
from app.shared import initialize_state, render_replay_disclosure


initialize_state()
st.title("Verification Results")
render_replay_disclosure()

artist = st.selectbox("Evaluation artist", ARTISTS)
st.subheader(f"Reference availability: {verification_level(artist)} eligible")
if verification_level(artist) == "PARTIAL":
    st.caption("No independently retrained reference model exists for this artist.")
else:
    st.caption("A reference adapter exists; FULL verification is not complete.")

if artist == "Vincent van Gogh":
    evidence_dir = Path(__file__).resolve().parents[2] / "results"
    v2 = json.loads((evidence_dir / "van_gogh_v2_retention_diagnostic.json").read_text())
    pilot = json.loads((evidence_dir / "uce_context_pilot_visual_review.json").read_text())
    st.error("No model is verified. UCE v2 failed retention and image sanity; the context pilot failed visual retention review.")
    st.subheader("Frozen UCE v2 diagnostics")
    a, b, c = st.columns(3)
    a.metric("Rembrandt retained probability ratio", f"{v2['retained_artist_probability_ratios']['rembrandt']:.3f}")
    b.metric("Dali retained probability ratio", f"{v2['retained_artist_probability_ratios']['salvador-dali']:.3f}")
    c.metric("Monet output RGB standard deviation", f"{v2['sanity_failure']['rgb_standard_deviation']:.3f}")
    st.caption("Classifier ratios are proxy scores on generated images; the Monet RGB sanity minimum was 0.08. These are diagnostics, not proof of forgetting.")
    st.subheader("Context-preservation pilot: visual review")
    for retained, observation in pilot["observations"].items():
        st.write(f"**{retained}:** {observation}")
    st.caption("One seed per retained artist; numeric pilot metrics have not been provided. No candidate was promoted.")
    st.subheader("Evaluation dimensions")
    for dimension in EVALUATION_DIMENSIONS:
        st.write(f"**{dimension}:** incomplete for final verification")
else:
    st.warning("No formal evaluation result is available for this artist.")
    for dimension in EVALUATION_DIMENSIONS:
        st.write(f"**{dimension}:** not measured")

st.caption("Future KID/FID reports must include sample counts; membership inference is an approximate proxy.")

