"""Simulated creator-permission controls."""

import streamlit as st

from app.replay_data import ARTISTS
from app.shared import add_request, initialize_state, render_replay_disclosure


initialize_state()
st.title("Creator Permissions")
render_replay_disclosure()
st.caption("All permission changes in this prototype are simulated.")

for artist in ARTISTS:
    state = st.session_state.permissions[artist]
    name_column, state_column, action_column = st.columns((3, 2, 2))
    name_column.write(artist)
    state_column.write(state)
    if state == "granted":
        if action_column.button("Revoke", key=f"revoke-{artist}"):
            add_request(artist, "revoke")
            st.rerun()
    elif state == "revoked":
        if action_column.button("Re-grant", key=f"regrant-{artist}"):
            add_request(artist, "regrant")
            st.rerun()
    else:
        action_column.write("Request pending")

