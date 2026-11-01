"""Generate page for the REPLAY application."""

import streamlit as st

from app.replay_data import ARTISTS
from app.shared import initialize_state, render_replay_disclosure


initialize_state()
st.title("Generate")
render_replay_disclosure()

mode = st.radio("Generation mode", ("Image to image", "Text to image"), horizontal=True)
artist = st.selectbox("Artist style", ARTISTS)
prompt = st.text_input("Optional prompt")

if mode == "Image to image":
    uploaded = st.file_uploader("Content image", type=("png", "jpg", "jpeg", "webp"))
    strength = st.slider("Style strength", 0.50, 0.75, 0.65, 0.05)
    if uploaded is not None:
        st.image(uploaded, caption="Held in this Streamlit session only")
else:
    strength = None

state = st.session_state.permissions[artist]
st.write(f"Permission state: **{state}**")
st.write("Serving model: **ORIGINAL (mock registry)**")

if st.button("Generate", type="primary"):
    st.warning(
        "No image was generated. This frozen REPLAY prototype cannot process arbitrary uploads. "
        "See Verification Results for measured pilot outputs and scores."
    )
    st.caption(f"Selected prompt: {prompt or '[artist style only]'}; strength: {strength}")

