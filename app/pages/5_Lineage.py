"""Lineage page for the REPLAY application."""

import streamlit as st

from app.shared import initialize_state, render_replay_disclosure


initialize_state()
st.title("Lineage")
render_replay_disclosure()

st.write("No measured dataset or model lineage exists yet.")
st.code(
    "request -> artist/artworks -> dataset version -> training run -> ORIGINAL\n"
    "ORIGINAL -> UCE exact revoked set -> candidate -> evaluation -> human review -> active",
    language="text",
)

if st.session_state.requests:
    st.subheader("Session requests")
    st.json(st.session_state.requests)

