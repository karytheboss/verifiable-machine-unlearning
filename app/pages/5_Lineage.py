"""Lineage page for the REPLAY application."""

import json
from pathlib import Path

import streamlit as st

from app.shared import initialize_state, render_replay_disclosure


initialize_state()
st.title("Lineage")
render_replay_disclosure()

results = Path(__file__).resolve().parents[2] / "results"
subset = json.loads((results / "wikiart_subset_build.json").read_text())
original = json.loads((results / "original_lora_balanced_v2.json").read_text())
modular = json.loads((results / "modular_van_gogh_extended_training_report.json").read_text())
st.write("Recorded artifacts and training reports are available; the current UI workflow is a CPU replay.")
st.write(f"**WikiArt curated subset:** {subset.get('record_count', 'see build report')} records. Source: `results/wikiart_subset_build.json`.")
st.write(f"**10-artist ORIGINAL training:** {original.get('steps_completed', 'see training report')} iterations. Source: `results/original_lora_balanced_v2.json`.")
st.write(f"**Isolated Van Gogh adapter:** {modular['steps_completed']} iterations; SHA-256 `{modular['adapter_sha256']}`. Stored on Drive, outside this repository.")
st.code(
    "WikiArt metadata -> 1,200-image curated subset -> balanced ORIGINAL LoRA\n"
    "ORIGINAL -> UCE candidate -> failed retention review -> NOT PROMOTED\n"
    "curated artist_train -> Van Gogh modular LoRA -> small style pilot -> NO REVOCATION CLAIM\n"
    "simulated request -> CPU lineage/version/audit smoke (dummy artifacts only)",
    language="text",
)

if st.session_state.requests:
    st.subheader("Session requests")
    st.json(st.session_state.requests)

