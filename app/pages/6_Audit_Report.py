"""Audit page for mock session events."""

import json
from pathlib import Path

import streamlit as st

from app.shared import initialize_state, render_replay_disclosure


initialize_state()
st.title("Audit Report")
render_replay_disclosure()
st.json(st.session_state.audit)
st.subheader("Recorded experimental decisions")
results = Path(__file__).resolve().parents[2] / "results"
uce = json.loads((results / "van_gogh_v2_retention_diagnostic.json").read_text())
modular = json.loads((results / "modular_van_gogh_700_vs_2400_comparison.json").read_text())
st.write(f"**UCE v2 Van Gogh candidate:** `{uce['decision']}`. Retained-style and image-sanity evidence blocked promotion.")
st.write(f"**Modular Van Gogh style pilot:** `{modular['decision']}`. No revocation effectiveness test or promotion was performed.")
st.caption("The download below contains simulated events from this browser session only; it is not an experimental audit record.")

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

