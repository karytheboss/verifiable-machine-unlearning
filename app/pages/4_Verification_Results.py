"""Verification dashboard without fabricated measurements."""

import streamlit as st

from app.replay_data import ARTISTS, EVALUATION_DIMENSIONS, verification_level
from app.shared import initialize_state, render_replay_disclosure


initialize_state()
st.title("Verification Results")
render_replay_disclosure()

artist = st.selectbox("Evaluation artist", ARTISTS)
st.subheader(f"Verification level: {verification_level(artist)}")
if verification_level(artist) == "PARTIAL":
    st.caption("No independently retrained reference model is planned for this artist.")

for dimension in EVALUATION_DIMENSIONS:
    st.write(f"**{dimension}:** not measured")

st.warning("FID and KID will always include sample counts; MIA will be labelled as a proxy.")

