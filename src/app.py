"""Streamlit front page for Facial Emotion Recognition.

Run from the project folder:
    streamlit run src/app.py
"""

import cv2
import numpy as np
import streamlit as st

from predictor import CLASS_NAMES, MODEL_PATH, EmotionPredictor

EMOJI = {"angry": "😠", "happy": "😄", "sad": "😢", "surprise": "😲"}

st.set_page_config(page_title="Facial Emotion Recognition", page_icon="🙂", layout="centered")


@st.cache_resource
def get_predictor():
    return EmotionPredictor()


def to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def show_results(results):
    if not results:
        st.warning("No face found. Try a clearer, front-facing photo with good lighting.")
        return
    for i, r in enumerate(results, start=1):
        title = f"Face {i}" if len(results) > 1 else "Detected emotion"
        st.markdown(
            f'<div class="result-card"><div>{title}</div>'
            f'<div class="emoji">{EMOJI[r["label"]]}</div>'
            f'<div class="label">{r["label"].title()}</div>'
            f'<div>{r["confidence"] * 100:.1f}% confidence</div></div>',
            unsafe_allow_html=True,
        )
        for name in sorted(CLASS_NAMES, key=lambda n: -r["probs"][n]):
            p = r["probs"][name]
            st.progress(int(round(p * 100)), text=f"{EMOJI[name]} {name}: {p * 100:.1f}%")


def analyse_image_bytes(data, predictor, min_face, key):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not read this file as an image.")
        return

    annotated, results = predictor.predict(image, min_face=min_face)

    left, right = st.columns([3, 2])
    with left:
        st.image(to_rgb(annotated), caption="Result", use_column_width=True)
        ok, png = cv2.imencode(".png", annotated)
        if ok:
            st.download_button(
                "Save result image",
                data=png.tobytes(),
                file_name="emotion_result.png",
                mime="image/png",
                key=f"download_{key}",
            )
    with right:
        show_results(results)


# ---------- Page ----------
MIN_FACE = 60

st.markdown(
    """
    <style>
    footer {visibility: hidden;}
    .hero {
        text-align: center;
        padding: 2rem 1rem 1.5rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%);
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero h1 {color: white; margin: 0; font-size: 2.4rem;}
    .hero p {margin: .5rem 0 0; font-size: 1.1rem; opacity: .9;}
    .option-card {
        text-align: center;
        padding: 1.5rem 1rem 1rem;
        border-radius: 16px;
        border: 1px solid rgba(128,128,128,.3);
        background: rgba(128,128,128,.06);
        margin-bottom: .75rem;
    }
    .option-card .icon {font-size: 3rem;}
    .option-card h3 {margin: .25rem 0;}
    .option-card p {opacity: .75; margin: 0;}
    .result-card {
        text-align: center;
        padding: 1rem;
        border-radius: 16px;
        background: rgba(37,117,252,.10);
        border: 1px solid rgba(37,117,252,.4);
        margin-bottom: 1rem;
    }
    .result-card .emoji {font-size: 3.5rem; line-height: 1.1;}
    .result-card .label {font-size: 1.6rem; font-weight: 700;}
    div.stButton > button {width: 100%; border-radius: 10px; padding: .6rem 0; font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>🙂 Facial Emotion Recognition</h1>'
    "<p>Find out the emotion on a face: "
    + " ".join(f"{EMOJI[c]} {c}" for c in CLASS_NAMES)
    + "</p></div>",
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error(f"Model not found at `{MODEL_PATH}`. Train and save it with Notebook/TrainModel.ipynb first.")
    st.stop()

with st.spinner("Loading model..."):
    predictor = get_predictor()

if "mode" not in st.session_state:
    st.session_state.mode = None


def set_mode(mode):
    st.session_state.mode = mode


if st.session_state.mode is None:
    st.markdown("### Choose an option")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            '<div class="option-card"><div class="icon">🖼️</div>'
            "<h3>Select photo</h3><p>Choose an image saved on your device</p></div>",
            unsafe_allow_html=True,
        )
        st.button("Select photo from device", on_click=set_mode, args=("upload",), type="primary")
    with col2:
        st.markdown(
            '<div class="option-card"><div class="icon">📸</div>'
            "<h3>Take photo</h3><p>Capture a photo with your camera</p></div>",
            unsafe_allow_html=True,
        )
        st.button("Take photo", on_click=set_mode, args=("camera",), type="primary")

else:
    st.button("← Back to options", on_click=set_mode, args=(None,))

    if st.session_state.mode == "upload":
        st.markdown("### 🖼️ Select photo from device")
        image_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    else:
        st.markdown("### 📸 Take photo")
        st.caption("Click **Take Photo** to capture. Use **Clear photo** to try again.")
        image_file = st.camera_input("Take a photo", label_visibility="collapsed")

    if image_file is not None:
        with st.spinner("Detecting emotion..."):
            analyse_image_bytes(image_file.getvalue(), predictor, MIN_FACE, key=st.session_state.mode)
