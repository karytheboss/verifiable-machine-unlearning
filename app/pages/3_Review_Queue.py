"""Human review gate for candidate model versions."""

import streamlit as st

from app.shared import initialize_state, render_replay_disclosure


initialize_state()
st.title("Review Queue")
render_replay_disclosure()

if not st.session_state.requests:
    st.write("No simulated requests have been submitted in this session.")
else:
    for request in st.session_state.requests:
        with st.expander(f"{request['request_id']}: {request['action']} {request['artist']}"):
            st.json(request)
            st.write("Candidate model: not created")
            st.write("Verification evidence: not measured")
            st.button(
                "Approve and promote",
                key=f"approve-{request['request_id']}",
                disabled=True,
                help="Enabled only after a candidate and verification evidence exist.",
            )

