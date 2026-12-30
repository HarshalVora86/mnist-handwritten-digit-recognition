from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = Path(__file__).with_name("mnist_digit_recognition.keras")

st.set_page_config(page_title="Digit Recognition",
                   page_icon="🔢", layout="centered")
st.markdown(
    """
    <style>
    :root { color-scheme: light; }
    .stApp {
        background: #f4f7fb !important;
        color: #172554 !important;
        --text-color: #172554;
        --background-color: #f4f7fb;
        --secondary-background-color: #ffffff;
        --primary-color: #2563eb;
    }
    .block-container { max-width: 900px; padding-top: 2.5rem; }
    h1, h2, h3, p, label,
    [data-testid="stMarkdownContainer"] *,
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stCaptionContainer"] {
        color: #172554 !important;
    }
    [data-testid="stFileUploader"] {
        background: #ffffff !important;
        border: 1px solid #dbe3f0;
        border-radius: 12px;
        padding: 0.75rem;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #ffffff !important;
        border: 1px dashed #94a3b8 !important;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: #334155 !important;
    }
    [data-testid="stCheckbox"] label {
        color: #334155 !important;
    }
    [data-testid="stAlert"] * {
        color: #1e3a8a !important;
    }
    [data-testid="stProgress"] > div {
        background: #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Handwritten Digit Recognition")
st.write("Upload an image of one handwritten digit and see the model's prediction.")

if not MODEL_PATH.is_file():
    st.error(
        f"Model file not found: {MODEL_PATH.name}. Keep it beside app.py.")
    st.stop()


@st.cache_resource
def load_digit_model():
    return tf.keras.models.load_model(str(MODEL_PATH))


model = load_digit_model()

upload_column, result_column = st.columns(2, gap="large")

with upload_column:
    st.subheader("Your image")
    uploaded_file = st.file_uploader(
        "Choose a PNG or JPEG image",
        type=["png", "jpg", "jpeg"],
    )
    invert_colors = st.checkbox(
        "Invert colors (dark digit on a light background)")

with result_column:
    st.subheader("Prediction")
    if uploaded_file is None:
        st.info("Upload an image to see the predicted digit and probabilities.")

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    with upload_column:
        st.image(image, caption="Uploaded image", width="stretch")

    image = image.resize((28, 28))
    if invert_colors:
        image = ImageOps.invert(image)

    model_input = np.asarray(
        image, dtype=np.float32).reshape(1, 28, 28, 1) / 255.0
    probabilities = model.predict(model_input, verbose=0)[0]
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit])

    with result_column:
        st.metric("Predicted digit", predicted_digit)
        st.write(f"Confidence: **{confidence:.2%}**")
        st.progress(confidence)
        st.caption("Probability for each digit")
        for digit, probability in enumerate(probabilities):
            st.progress(float(probability), text=f"{digit}: {probability:.1%}")
