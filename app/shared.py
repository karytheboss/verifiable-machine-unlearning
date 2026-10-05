"""Shared Streamlit state and disclosure components."""

from typing import Any

import streamlit as st

from app.replay_data import ARTISTS


def initialize_state() -> None:
    if "permissions" not in st.session_state:
        st.session_state.permissions = {artist: "granted" for artist in ARTISTS}
    if "requests" not in st.session_state:
        st.session_state.requests = []
    if "audit" not in st.session_state:
        st.session_state.audit = [
            {
                "event": "replay.session_started",
                "actor": "local-user",
                "evidence": "mock workflow only",
            }
        ]


def add_request(artist: str, action: str) -> None:
    request_id = f"replay-{len(st.session_state.requests) + 1:04d}"
    target_state = "revocation_pending" if action == "revoke" else "regrant_pending"
    request: dict[str, Any] = {
        "request_id": request_id,
        "artist": artist,
        "action": action,
        "status": "submitted",
        "target_state": target_state,
        "simulated": True,
    }
    st.session_state.requests.append(request)
    st.session_state.permissions[artist] = target_state
    st.session_state.audit.append(
        {
            "event": "request.submitted",
            "actor": "local-user",
            "request_id": request_id,
            "artist": artist,
            "action": action,
            "simulated": True,
        }
    )


def render_replay_disclosure() -> None:
    st.info(
        "REPLAY mode: workflow state is simulated and model outputs/metrics are not yet "
        "available. No experimental result is claimed on this page."
    )

