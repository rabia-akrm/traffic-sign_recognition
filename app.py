"""Streamlit web app for Traffic Sign Recognition."""

import os

import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model

from config import IMG_SIZE, MODEL_PATH, NUM_CLASSES
from utils.sign_names import get_all_classes, get_sign_action, get_sign_name

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="centered")

st.title("Traffic Sign Recognition")
st.write("Upload a traffic sign image to know **sign ka naam** aur **kya karna hai**.")

with st.expander("📋 All 43 Traffic Sign Classes (poori list)"):
    for item in get_all_classes(urdu=True):
        st.markdown(
            f"**Class {item['class_id']}:** {item['sign_name']}  \n"
            f"→ {item['action']}"
        )


@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)


def preprocess_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read the uploaded image.")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


def predict(image_bytes):
    model = load_trained_model()
    img = preprocess_image(image_bytes)
    probabilities = model.predict(img, verbose=0)[0]

    top_indices = np.argsort(probabilities)[::-1][:3]
    results = []
    for idx in top_indices:
        class_id = int(idx)
        results.append(
            {
                "class_id": class_id,
                "sign_name": get_sign_name(class_id, urdu=True),
                "sign_name_en": get_sign_name(class_id, urdu=False),
                "action": get_sign_action(class_id, urdu=True),
                "confidence": float(probabilities[idx] * 100),
            }
        )
    return results


if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Train first: `python train.py`")
    st.stop()

uploaded_file = st.file_uploader("Choose a traffic sign image", type=["jpg", "jpeg", "png", "ppm"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Predicting..."):
        try:
            results = predict(uploaded_file.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    top = results[0]

    st.subheader("Result")
    st.success(f"**Sign (Urdu):** {top['sign_name']}")
    st.success(f"**Sign (English):** {top['sign_name_en']}")
    st.warning(f"**Kya Karna Hai:** {top['action']}")
    st.info(f"**Confidence:** {top['confidence']:.2f}%")
    st.caption(f"Class ID: {top['class_id']} / {NUM_CLASSES - 1}")

    st.subheader("Top 3 Predictions")
    for i, result in enumerate(results, 1):
        st.write(
            f"{i}. **Class {result['class_id']} — {result['sign_name']}** "
            f"({result['confidence']:.2f}%)"
        )

else:
    st.caption("Supported formats: JPG, PNG, PPM")
