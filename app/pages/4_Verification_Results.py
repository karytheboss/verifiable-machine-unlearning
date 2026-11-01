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
    modular = json.loads((evidence_dir / "modular_van_gogh_700_vs_2400_comparison.json").read_text())
    st.error("No model is verified or promoted. UCE v2 failed retention and image sanity. The modular style pilot is exploratory and does not measure forgetting.")
    st.subheader("Isolated Van Gogh adapter: paired style pilot")
    st.caption("BASE and 700/2400-iteration adapters used the same prompts, seeds, and content. BASE image files were byte-identical. Two seeds per mode; results are exploratory.")
    base, short, long = modular["base"], modular["adapter_700"], modular["adapter_2400"]
    st.write("Artist-probe probability on generated outputs (trained on real WikiArt):")
    st.dataframe({
        "Variant": ["BASE", "700 iterations", "2400 iterations"],
        "Text to image": [base["txt2img_artist_probe_probability"], short["txt2img_artist_probe_probability"], long["txt2img_artist_probe_probability"]],
        "Image to image": [base["img2img_artist_probe_probability"], short["img2img_artist_probe_probability"], long["img2img_artist_probe_probability"]],
        "DINO input similarity": [base["img2img_dino_input_cosine"], short["img2img_dino_input_cosine"], long["img2img_dino_input_cosine"]],
    }, hide_index=True)
    st.warning("Longer training improved the text-to-image CLIP margin but reduced the artist-probe scores relative to 700 iterations. All CLIP margins remained negative. No modular revocation output was evaluated.")
    figure = evidence_dir / "figures" / "modular_artist_probe.png"
    if figure.exists():
        st.image(str(figure), caption="Exploratory artist-probe scores; n=2 per mode and variant")
    st.subheader("Frozen UCE v2 diagnostics")
    a, b, c = st.columns(3)
    a.metric("Rembrandt retained probability ratio", f"{v2['retained_artist_probability_ratios']['rembrandt']:.3f}")
    b.metric("Dali retained probability ratio", f"{v2['retained_artist_probability_ratios']['salvador-dali']:.3f}")
    c.metric("Monet output RGB standard deviation", f"{v2['sanity_failure']['rgb_standard_deviation']:.3f}")
    st.caption("Classifier ratios are proxy scores on generated images; the Monet RGB sanity minimum was 0.08. These are diagnostics, not proof of forgetting.")
    figure = evidence_dir / "figures" / "uce_retention_proxy.png"
    if figure.exists():
        st.image(str(figure), caption="UCE v2 retained-style proxy; failed review gate")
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

