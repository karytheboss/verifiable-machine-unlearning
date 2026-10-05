"""Audit page for mock session events."""

import json

import streamlit as st

from app.shared import initialize_state, render_replay_disclosure


initialize_state()
st.title("Audit Report")
render_replay_disclosure()
st.json(st.session_state.audit)

payload = json.dumps(
    {
        "mode": "replay",
        "simulated": True,
        "experimental_results": False,
        "events": st.session_state.audit,
    },
    indent=2,
)
st.download_button(
    "Download mock audit JSON",
    data=payload,
    file_name="mock-audit.json",
    mime="application/json",
)

