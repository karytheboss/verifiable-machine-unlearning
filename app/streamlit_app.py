"""Entry page for the CPU-only REPLAY interface."""

import streamlit as st

from app.shared import initialize_state, render_replay_disclosure


st.set_page_config(page_title="Verifiable Machine Unlearning", layout="wide")
initialize_state()

st.title("Verifiable Machine Unlearning")
st.caption("Responsible AI research prototype")
render_replay_disclosure()

st.subheader("Purpose")
st.write(
    "Explore a simulated creator removal workflow and the recorded model-editing "
    "experiments. The measured UCE candidate failed retention checks; no candidate "
    "passed human review or became active."
)

st.subheader("Important limits")
st.write(
    "This prototype does not claim complete concept elimination and makes no legal "
    "determination about copyright. Creator consent and revocation are simulated."
)

active_requests = len(st.session_state.requests)
left, middle, right = st.columns(3)
left.metric("Mode", "REPLAY")
middle.metric("Active model", "ORIGINAL (mock)")
right.metric("Requests this session", active_requests)

